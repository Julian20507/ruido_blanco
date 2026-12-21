#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Captura de audio, FFT en tiempo real y marcado manual de armónicos.

Uso:
    python interferometro_acustico.py            # micrófono real
    python interferometro_acustico.py --demo     # señal de prueba
    python interferometro_acustico.py --list     # lista dispositivos de audio
    python interferometro_acustico.py --device 3 # elegir dispositivo por índice

Dependencias:
    pip install numpy scipy sounddevice pyqtgraph PyQt5
"""

import argparse
import csv
import sys
import threading
import time
import os

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

FS = 48000
PAD = 4


def fit_lorentzian(freq, power, peak_frequency, half_width_bins=10):
    """Fit a Lorentzian to linearly spaced power-spectrum bins."""
    if len(freq) < 2:
        raise ValueError("El espectro no tiene suficientes puntos.")
    bin_width = freq[1] - freq[0]
    resolution = bin_width * PAD
    peak_index = int(np.argmin(np.abs(freq - peak_frequency)))
    first = max(0, peak_index - half_width_bins * PAD)
    last = min(len(freq), peak_index + half_width_bins * PAD + 1)
    indices = np.arange(first, last, PAD)
    x, y = freq[indices], power[indices]
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if len(x) < 6:
        raise ValueError("Hay menos de seis puntos para el ajuste.")

    def lorentzian(frequency, baseline, height, center, gamma):
        return baseline + height / (1 + ((frequency - center) / gamma) ** 2)

    baseline = max(0.0, float(np.min(y)))
    height = float(np.max(y) - baseline)
    if height <= 0:
        raise ValueError("No se distingue el pico sobre el fondo.")
    parameters, covariance = curve_fit(
        lorentzian,
        x,
        y,
        p0=(baseline, height, float(x[np.argmax(y)]), 2 * resolution),
        bounds=(
            (0.0, 0.0, float(x[0]), 0.1 * resolution),
            (float(np.max(y)), np.inf, float(x[-1]),
             2 * float(x[-1] - x[0])),
        ),
        maxfev=10000,
    )
    residuals = y - lorentzian(x, *parameters)
    total_squares = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = (
        1.0 - float(np.sum(residuals ** 2)) / total_squares
        if total_squares > 0 else float("nan"))
    normalized_rmse = (
        float(np.sqrt(np.mean(residuals ** 2)) / parameters[1])
        if parameters[1] > 0 else float("inf"))
    left = residuals[x < parameters[2]]
    right = residuals[x > parameters[2]]
    asymmetry = (
        float(abs(np.mean(left) - np.mean(right)) / parameters[1])
        if len(left) and len(right) and parameters[1] > 0
        else float("nan"))
    center_variance = float(covariance[2, 2])
    sigma = (
        float(np.sqrt(center_variance))
        if np.isfinite(center_variance) and center_variance >= 0
        else None)
    return {
        "freq": float(parameters[2]),
        "sigma": sigma,
        "gamma": float(parameters[3]),
        "r_squared": r_squared,
        "normalized_rmse": normalized_rmse,
        "asymmetry": asymmetry,
        "near_edge": min(parameters[2] - x[0], x[-1] - parameters[2]) < resolution,
    }


def find_resonances(freq, db, fmin, fmax, prominence_db, min_sep_hz=30.0):
    """Detect peaks and refine their frequencies with parabolic interpolation."""
    if len(freq) < 2:
        return np.zeros((0, 2))
    df = freq[1] - freq[0]
    i0 = int(np.searchsorted(freq, fmin))
    i1 = int(np.searchsorted(freq, fmax))
    if i1 - i0 < 5:
        return np.zeros((0, 2))
    pk, _ = find_peaks(
        db[i0:i1], prominence=prominence_db,
        distance=max(1, int(min_sep_hz / df)))
    peaks = []
    for k in pk + i0:
        if 0 < k < len(db) - 1:
            left, center, right = db[k - 1:k + 2]
            denominator = left - 2 * center + right
            offset = (0.5 * (left - right) / denominator
                      if denominator != 0 else 0.0)
            offset = float(np.clip(offset, -1, 1))
            peaks.append((
                freq[k] + offset * df,
                center - 0.25 * (left - right) * offset))
    return np.array(peaks).reshape(-1, 2)


def assign_orders(frequencies, levels, top=14):
    """Assign harmonic numbers when detected peaks form an approximate comb."""
    frequencies = np.asarray(frequencies, float)
    levels = np.asarray(levels, float)
    orders = np.zeros(len(frequencies), int)
    if len(frequencies) < 3:
        return orders

    strong = np.argsort(levels)[::-1][:top]
    strong_frequencies = frequencies[strong]
    weights = levels[strong] - levels[strong].min() + 3.0
    highest_frequency = strong_frequencies.max()
    candidates = {
        round(frequency / divisor, 1)
        for frequency in strong_frequencies[:6]
        for divisor in range(1, 9)
    }

    best_score, fundamental = 0.0, None
    for candidate in candidates:
        if candidate < 40 or highest_frequency / candidate < 3:
            continue
        indices = np.round(strong_frequencies / candidate)
        matched = (
            (indices >= 1)
            & (np.abs(strong_frequencies - indices * candidate) < 0.03 * candidate)
        )
        if matched.sum() < 3:
            continue
        teeth = max(1, int(highest_frequency / candidate + 0.5))
        hits = len(set(indices[matched].astype(int)))
        score = weights[matched].sum() * hits / teeth
        if score > best_score:
            best_score, fundamental = score, candidate
    if fundamental is None:
        return orders

    chosen = {}
    for _ in range(4):
        indices = np.round(frequencies / fundamental).astype(int)
        matched = (
            (indices >= 1)
            & (np.abs(frequencies - indices * fundamental) < 0.03 * fundamental)
        )
        chosen = {}
        for index in np.where(matched)[0]:
            order = indices[index]
            if order not in chosen or levels[index] > levels[chosen[order]]:
                chosen[order] = index
        if len(chosen) < 3:
            return orders
        order_values = np.array(list(chosen), float)
        peak_values = np.array([frequencies[i] for i in chosen.values()])
        fundamental = np.sum(order_values * peak_values) / np.sum(order_values ** 2)

    strong_set = set(strong.tolist())
    highest_order = max(
        (order for order, index in chosen.items() if index in strong_set),
        default=0)
    for order, index in chosen.items():
        if order <= highest_order + 1:
            orders[index] = order
    return orders


class Ring:
    """Thread-safe circular buffer containing the latest audio samples."""

    def __init__(self, seconds=8):
        self.buf = np.zeros(int(FS * seconds), np.float32)
        self.pos = 0
        self.filled = 0
        self.lock = threading.Lock()

    def write(self, samples):
        with self.lock:
            size, count = len(self.buf), len(samples)
            if count >= size:
                self.buf[:] = samples[-size:]
                self.pos, self.filled = 0, size
                return
            end = self.pos + count
            if end <= size:
                self.buf[self.pos:end] = samples
            else:
                first_count = size - self.pos
                self.buf[self.pos:] = samples[:first_count]
                self.buf[:end - size] = samples[first_count:]
            self.pos = end % size
            self.filled = min(size, self.filled + count)

    def read_last(self, count):
        with self.lock:
            if self.filled < count:
                return None
            indices = (self.pos - count + np.arange(count)) % len(self.buf)
            return self.buf[indices].astype(np.float64)

    def clear(self):
        with self.lock:
            self.buf.fill(0)
            self.pos = 0
            self.filled = 0

    def stop(self):
        pass


class SoundSource(Ring):
    def __init__(self, device=None):
        super().__init__()
        import sounddevice as sd
        self.stream = sd.InputStream(
            samplerate=FS, channels=1, dtype="float32",
            device=device, callback=self._callback)
        self.stream.start()

    def _callback(self, indata, frames, time_info, status):
        del frames, time_info, status
        self.write(indata[:, 0].copy())

    def stop(self):
        self.stream.stop()
        self.stream.close()


class DemoSource(Ring):
    """Test signal containing harmonics of 440 Hz and a small amount of noise."""

    def __init__(self):
        super().__init__()
        self.running = True
        self.orders = np.arange(1, 25)
        self.phase = np.random.rand(len(self.orders)) * 2 * np.pi
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        block_size = 2400
        block_time = block_size / FS
        sample_time = np.arange(1, block_size + 1) / FS
        next_time = time.monotonic()
        while self.running:
            frequencies = self.orders * 440.0
            phases = (
                self.phase[:, None]
                + 2 * np.pi * frequencies[:, None] * sample_time[None, :])
            amplitudes = 0.05 / self.orders
            block = (
                amplitudes[:, None] * np.sin(phases)).sum(axis=0)
            block += 0.002 * np.random.randn(block_size)
            self.phase = phases[:, -1] % (2 * np.pi)
            self.write(block.astype(np.float32))
            next_time += block_time
            time.sleep(max(0.0, next_time - time.monotonic()))

    def stop(self):
        self.running = False


def build_gui_classes():
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

    class MainWindow(QtWidgets.QMainWindow):
        def __init__(self, demo=False, device=None):
            super().__init__()
            self.setWindowTitle("Analizador de audio - FFT en tiempo real")
            self.resize(1400, 850)
            self.demo = demo
            self.source = None
            self.avg = None
            self.freq = None
            self.amplitude = None
            self.db = None
            self.time_seconds = None
            self.time_signal = None
            self.frozen_spectrum = None
            self.frozen_time = None
            self.last_t = time.monotonic()
            self.live_peaks = np.zeros((0, 2))
            self.live_orders = np.zeros(0, int)
            self.frozen_peaks = None
            self._win_cache = (None, None)
            self.labels = []
            self._build_ui(device)
            self._start_source(device)
            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self.update_view)
            self.timer.start(120)

        def _spin(self, low, high, value, step, decimals=1, suffix=""):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(low, high)
            spin.setDecimals(decimals)
            spin.setSingleStep(step)
            spin.setValue(value)
            if suffix:
                spin.setSuffix(suffix)
            return spin

        def _build_ui(self, device):
            central = QtWidgets.QWidget()
            self.setCentralWidget(central)
            layout = QtWidgets.QHBoxLayout(central)

            self.views = QtWidgets.QTabWidget()
            self.plot = pg.PlotWidget()
            self.plot.setLabel("bottom", "Frecuencia", units="Hz")
            self.plot.setLabel("left", "Amplitud relativa", units="u.a.")
            self.plot.showGrid(x=True, y=True, alpha=0.3)
            self.plot.getViewBox().setMouseEnabled(x=True, y=True)
            self.plot.setXRange(0, 6000, padding=0)
            self.plot.enableAutoRange(axis="y")
            self.views.addTab(self.plot, "Espectro FFT")
            self.curve = self.plot.plot(pen=pg.mkPen("c", width=1.5))
            self.curve.setClipToView(True)
            self.curve.setDownsampling(auto=True, method="peak")
            self.scatter = pg.ScatterPlotItem(
                size=9, pen=pg.mkPen(None), brush=pg.mkBrush(255, 60, 60))
            self.plot.addItem(self.scatter)
            self.plot.scene().sigMouseClicked.connect(self._plot_clicked)
            self.cursor = pg.InfiniteLine(
                pos=1000, angle=90, movable=True, pen=pg.mkPen("y", width=2),
                label="{value:0.2f} Hz",
                labelOpts=dict(position=0.95, color="y"))
            self.plot.addItem(self.cursor)

            self.time_plot = pg.PlotWidget()
            self.time_plot.setLabel("bottom", "Tiempo", units="s")
            self.time_plot.setLabel("left", "Amplitud de audio", units="u.a.")
            self.time_plot.showGrid(x=True, y=True, alpha=0.3)
            self.time_plot.getViewBox().setMouseEnabled(x=True, y=True)
            self.time_curve = self.time_plot.plot(
                pen=pg.mkPen("c", width=1.2))
            self.time_curve.setClipToView(True)
            self.time_curve.setDownsampling(auto=True, method="peak")
            self.views.addTab(self.time_plot, "Interferograma")
            layout.addWidget(self.views, 4)

            panel = QtWidgets.QWidget()
            panel.setMaximumWidth(560)
            controls = QtWidgets.QVBoxLayout(panel)
            layout.addWidget(panel, 1)

            self.side_tabs = QtWidgets.QTabWidget()
            settings_page = QtWidgets.QWidget()
            settings_layout = QtWidgets.QVBoxLayout(settings_page)
            peaks_page = QtWidgets.QWidget()
            peaks_page_layout = QtWidgets.QVBoxLayout(peaks_page)
            self.side_tabs.addTab(settings_page, "Ajustes")
            self.side_tabs.addTab(peaks_page, "Picos")
            self.side_tabs.setTabEnabled(1, False)
            controls.addWidget(self.side_tabs, 1)

            audio_group = QtWidgets.QGroupBox("Entrada de audio")
            audio_form = QtWidgets.QFormLayout(audio_group)
            self.dev_combo = QtWidgets.QComboBox()
            if self.demo:
                self.dev_combo.addItem("DEMO (señal de prueba)", None)
                self.dev_combo.setEnabled(False)
            else:
                import sounddevice as sd
                self.dev_combo.addItem("Predeterminado del sistema", None)
                apis = sd.query_hostapis()
                for index, info in enumerate(sd.query_devices()):
                    if info["max_input_channels"] > 0:
                        self.dev_combo.addItem(
                            f"{index}: {info['name']} ({apis[info['hostapi']]['name']})",
                            index)
                if device is not None:
                    selected = self.dev_combo.findData(device)
                    if selected >= 0:
                        self.dev_combo.setCurrentIndex(selected)
                self.dev_combo.currentIndexChanged.connect(
                    lambda _: self._start_source(self.dev_combo.currentData()))
            audio_form.addRow("Micrófono", self.dev_combo)
            settings_layout.addWidget(audio_group)

            spectrum_group = QtWidgets.QGroupBox("FFT y detección de picos")
            form = QtWidgets.QFormLayout(spectrum_group)
            self.win_spin = self._spin(0.1, 4.0, 1.0, 0.1, 2, " s")
            self.win_spin.setToolTip(
                "La resolución real es aproximadamente 1/T. "
                "Para 1 Hz, use una ventana de 1 s.")
            self.win_spin.valueChanged.connect(self.reset_average)
            self.win_combo = QtWidgets.QComboBox()
            self.win_combo.addItems(["Uniforme", "Hann"])
            self.win_combo.currentIndexChanged.connect(self.reset_average)
            self.tau = self._spin(0.5, 120, 25.0, 1.0, 1, " s")
            self.prom = self._spin(1, 60, 10.0, 1.0, 1, " dB")
            self.fmin = self._spin(0, 20000, 60, 10, 0, " Hz")
            self.fmax = self._spin(500, FS / 2, 4000, 500, 0, " Hz")
            self.scale_combo = QtWidgets.QComboBox()
            self.scale_combo.addItems(["dB (SignalScope)", "Lineal (u.a.)"])
            self.scale_combo.setCurrentIndex(1)
            self.scale_combo.currentIndexChanged.connect(self._update_display)
            self.fmin.valueChanged.connect(self._fmin_changed)
            self.fmax.valueChanged.connect(self._fmax_changed)
            form.addRow("Ventana (≈1/resolución)", self.win_spin)
            form.addRow("Ventana", self.win_combo)
            form.addRow("Promedio exponencial", self.tau)
            form.addRow("Prominencia mínima", self.prom)
            form.addRow("Frecuencia mínima", self.fmin)
            form.addRow("Frecuencia máxima", self.fmax)
            form.addRow("Escala vertical", self.scale_combo)

            self.freeze = QtWidgets.QPushButton("Congelar espectro (foto)")
            self.freeze.setCheckable(True)
            self.freeze.toggled.connect(self._freeze_changed)
            form.addRow(self.freeze)
            reset_measurement = QtWidgets.QPushButton("Reiniciar medida")
            reset_measurement.setToolTip(
                "Borra el promedio FFT y el audio acumulado, y empieza a medir "
                "de nuevo.")
            reset_measurement.clicked.connect(self.reset_measurement)
            form.addRow(reset_measurement)
            self.autoy = QtWidgets.QCheckBox("Autoescala vertical")
            self.autoy.setChecked(True)
            self.autoy.toggled.connect(
                lambda enabled: self.plot.enableAutoRange(
                    axis="y", enable=enabled))
            form.addRow(self.autoy)
            reset_zoom = QtWidgets.QPushButton("Restablecer zoom")
            reset_zoom.clicked.connect(self.reset_zoom)
            form.addRow(reset_zoom)
            settings_layout.addWidget(spectrum_group)
            settings_layout.addStretch(1)

            peaks_group = QtWidgets.QGroupBox("Armónicos y frecuencias")
            peaks_layout = QtWidgets.QVBoxLayout(peaks_group)
            self.peak_table = QtWidgets.QTableWidget(0, 4)
            self.peak_table.setHorizontalHeaderLabels(
                ["Armónico", "Frecuencia (Hz)", "σν (Hz)", "Ajuste"])
            self.peak_table.horizontalHeaderItem(2).setToolTip(
                "Incertidumbre formal del centro del ajuste lorentziano. "
                "Puede ser optimista; los bins espaciados 1/T reducen la "
                "correlación debida al zero-padding.")
            self.peak_table.horizontalHeaderItem(3).setToolTip(
                "Indicador orientativo. Marca para revisar ajustes con mucha "
                "incertidumbre, residuos grandes/asimétricos o picos solapados; "
                "no descarta ningún pico automáticamente.")
            self.peak_table.setEditTriggers(
                QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
            self.peak_table.setSelectionBehavior(
                QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
            self.peak_table.setSelectionMode(
                QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
            self.peak_table.verticalHeader().setVisible(False)
            self.peak_table.horizontalHeader().setStretchLastSection(True)
            peaks_layout.addWidget(self.peak_table, 1)
            export_peaks_button = QtWidgets.QPushButton("Exportar tabla a CSV…")
            export_peaks_button.clicked.connect(self.export_peak_table)
            peaks_layout.addWidget(export_peaks_button)
            self.edit_peak_button = QtWidgets.QPushButton(
                "Editar pico seleccionado…")
            self.edit_peak_button.clicked.connect(self.edit_selected_peak)
            peaks_layout.addWidget(self.edit_peak_button)
            self.remove_peak_button = QtWidgets.QPushButton(
                "Quitar pico seleccionado")
            self.remove_peak_button.clicked.connect(self.remove_selected_peak)
            peaks_layout.addWidget(self.remove_peak_button)
            self.number_button = QtWidgets.QPushButton(
                "Numerar pico seleccionado (Ctrl+N)")
            self.number_button.setShortcut(QtGui.QKeySequence("Ctrl+N"))
            self.number_button.clicked.connect(self.number_next_peak)
            peaks_layout.addWidget(self.number_button)
            self.clear_numbers_button = QtWidgets.QPushButton(
                "Borrar numeración de todos (Ctrl+B)")
            self.clear_numbers_button.setShortcut(QtGui.QKeySequence("Ctrl+B"))
            self.clear_numbers_button.clicked.connect(self.clear_numbering)
            peaks_layout.addWidget(self.clear_numbers_button)
            self.trim_button = QtWidgets.QPushButton(
                "Quitar picos sin numerar (Ctrl+D)")
            self.trim_button.setShortcut(QtGui.QKeySequence("Ctrl+D"))
            self.trim_button.clicked.connect(self.remove_unnumbered)
            peaks_layout.addWidget(self.trim_button)
            self.cursor_peak_button = QtWidgets.QPushButton(
                "Agregar pico en el cursor")
            self.cursor_peak_button.clicked.connect(self.add_cursor_peak)
            peaks_layout.addWidget(self.cursor_peak_button)
            add_peak_button = QtWidgets.QPushButton(
                "Agregar pico por frecuencia…")
            add_peak_button.clicked.connect(self.add_peak_dialog)
            peaks_layout.addWidget(add_peak_button)
            back_button = QtWidgets.QPushButton(
                "Volver al vivo (descarta ediciones)")
            back_button.clicked.connect(lambda: self.freeze.setChecked(False))
            peaks_layout.addWidget(back_button)
            peaks_page_layout.addWidget(peaks_group)

            self.status = QtWidgets.QLabel(
                "En vivo: use la rueda para hacer zoom y arrastre para desplazarse. "
                "Congele el espectro para editar los picos.")
            self.status.setWordWrap(True)
            controls.addWidget(self.status)
            self.shortcuts_hint = QtWidgets.QLabel(
                "Atajos (espectro congelado):\n"
                "Ctrl+N  numera el pico seleccionado\n"
                "Ctrl+B  borra la numeración de todos\n"
                "Ctrl+D  elimina los picos sin numerar")
            self.shortcuts_hint.setStyleSheet(
                "color: #888; font-size: 11px;")
            controls.addWidget(self.shortcuts_hint)
            self._set_editing_enabled(False)

        def _set_editing_enabled(self, enabled):
            self.edit_peak_button.setEnabled(enabled)
            self.remove_peak_button.setEnabled(enabled)
            self.number_button.setEnabled(enabled)
            self.clear_numbers_button.setEnabled(enabled)
            self.trim_button.setEnabled(enabled)

        def _start_source(self, device):
            if self.source is not None:
                self.source.stop()
                self.source = None
            try:
                self.source = DemoSource() if self.demo else SoundSource(device)
            except Exception as exc:
                self.status.setText(f"No se pudo abrir el micrófono: {exc}")
                QtWidgets.QMessageBox.critical(
                    self, "Audio", f"No se pudo abrir el dispositivo:\n{exc}")
            self.reset_average()

        def _fmin_changed(self, value):
            if value >= self.fmax.value():
                self.fmax.setValue(min(FS / 2, value + 100))

        def _fmax_changed(self, value):
            if value <= self.fmin.value():
                self.fmin.setValue(max(0, value - 100))

        def reset_average(self, *_):
            self.avg = None
            self._win_cache = (None, None)

        def reset_measurement(self):
            if self.freeze.isChecked():
                self.freeze.setChecked(False)
            if self.source is not None:
                self.source.clear()
            self.avg = None
            self.freq = None
            self.db = None
            self.amplitude = None
            self.time_seconds = None
            self.time_signal = None
            self.live_peaks = np.zeros((0, 2))
            self.live_orders = np.zeros(0, int)
            self.frozen_peaks = None
            self.frozen_spectrum = None
            self.frozen_time = None
            self.curve.setData([], [])
            self.time_curve.setData([], [])
            self.scatter.setData([], [])
            self.peak_table.setRowCount(0)
            for label in self.labels:
                label.setVisible(False)
            self.last_t = time.monotonic()
            self.status.setText(
                "Medición reiniciada. Esperando audio nuevo para llenar "
                "la ventana FFT…")

        def reset_zoom(self):
            self.plot.setXRange(0, min(6000, self.fmax.value()), padding=0)
            if self.autoy.isChecked():
                self.plot.enableAutoRange(axis="y")

        def _update_display(self, *_):
            use_db = self.scale_combo.currentIndex() == 0
            self.plot.setLabel(
                "left", "Nivel" if use_db else "Amplitud relativa",
                units="dB" if use_db else "u.a.")
            if self.freq is None:
                return
            freq, db, amplitude = self._display_spectrum()
            self.curve.setData(freq, db if use_db else amplitude)
            peaks, orders = self._active_peaks()
            self._draw_peaks(peaks, orders)
            if self.autoy.isChecked():
                self.plot.enableAutoRange(axis="y")

        def _display_spectrum(self):
            if self.frozen_spectrum is not None:
                return self.frozen_spectrum
            return self.freq, self.db, self.amplitude

        def _window(self, size):
            key = (size, self.win_combo.currentIndex())
            if self._win_cache[0] != key:
                window = np.ones(size) if key[1] == 0 else np.hanning(size)
                self._win_cache = (key, window)
            return self._win_cache[1]

        def update_view(self):
            now = time.monotonic()
            dt = max(0.0, now - self.last_t)
            self.last_t = now
            if self.freeze.isChecked() or self.source is None:
                return
            size = int(round(self.win_spin.value() * FS))
            samples = self.source.read_last(size)
            if samples is None:
                self.status.setText(
                    "Esperando muestras para completar la ventana FFT…")
                return

            samples -= samples.mean()
            self.time_seconds = np.arange(size) / FS
            self.time_signal = samples.copy()
            self.time_curve.setData(self.time_seconds, self.time_signal)
            window = self._window(size)
            nfft = size * PAD
            spectrum = np.fft.rfft(samples * window, n=nfft)
            kmax = min(len(spectrum), int(self.fmax.value() * nfft / FS) + 1)
            power = (np.abs(spectrum[:kmax]) / (window.sum() / 2)) ** 2
            if self.avg is None or len(self.avg) != len(power):
                self.avg = power.copy()
            else:
                alpha = 1 - np.exp(-dt / self.tau.value())
                self.avg += alpha * (power - self.avg)
            self.freq = np.arange(kmax) * FS / nfft
            self.db = 10 * np.log10(self.avg + 1e-20)
            self.amplitude = np.sqrt(self.avg)
            display_freq, display_db, display_amplitude = self._display_spectrum()
            values = display_db if self.scale_combo.currentIndex() == 0 else display_amplitude
            self.curve.setData(display_freq, values)

            self.live_peaks = find_resonances(
                self.freq, self.db, self.fmin.value(), self.fmax.value(),
                self.prom.value())
            self.live_orders = (
                assign_orders(self.live_peaks[:, 0], self.live_peaks[:, 1])
                if len(self.live_peaks) else np.zeros(0, int))
            self._draw_peaks(self.live_peaks, self.live_orders)
            self._refresh_peak_table(self.live_peaks, self.live_orders)
            self.status.setText(
                f"En vivo · {len(self.live_peaks)} picos detectados · "
                "congele para editarlos.")

        def _draw_peaks(self, peaks, orders):
            display_freq, display_db, display_amplitude = self._display_spectrum()
            values = display_db if self.scale_combo.currentIndex() == 0 else display_amplitude
            if len(peaks):
                levels = np.interp(peaks[:, 0], display_freq, values)
                if self.frozen_peaks is not None:
                    colors = {
                        "OK": (40, 180, 90),
                        "Revisar": (255, 170, 0),
                        "No ajusta": (220, 60, 60),
                    }
                    spots = [
                        {
                            "pos": (peak[0], level),
                            "brush": pg.mkBrush(colors.get(
                                self.frozen_peaks[index].get("quality"),
                                (255, 60, 60))),
                            "pen": pg.mkPen(None),
                            "size": 10,
                        }
                        for index, (peak, level) in enumerate(zip(peaks, levels))
                    ]
                    self.scatter.setData(spots=spots)
                else:
                    self.scatter.setData(peaks[:, 0], levels)
            else:
                self.scatter.setData([], [])
            while len(self.labels) < len(peaks):
                label = pg.TextItem(anchor=(0.5, 1.3), color=(255, 220, 0))
                self.plot.addItem(label)
                self.labels.append(label)
            for index, label in enumerate(self.labels):
                if index < len(peaks) and orders[index] > 0:
                    label.setText(f"n={orders[index]}")
                    level = np.interp(peaks[index, 0], display_freq, values)
                    label.setPos(peaks[index, 0], level)
                    label.setVisible(True)
                else:
                    label.setVisible(False)

        def _active_peaks(self):
            if self.frozen_peaks is not None:
                if not self.frozen_peaks:
                    return np.zeros((0, 2)), np.zeros(0, int)
                peaks = np.array([
                    [peak["freq"], peak["level"]]
                    for peak in self.frozen_peaks])
                orders = np.array(
                    [peak["n"] for peak in self.frozen_peaks], int)
                return peaks, orders
            return self.live_peaks, self.live_orders

        def _refresh_peak_table(self, peaks, orders):
            self.peak_table.setRowCount(len(peaks))
            for row, (peak, order) in enumerate(zip(peaks, orders)):
                harmonic = str(int(order)) if order > 0 else "Sin asignar"
                self.peak_table.setItem(
                    row, 0, QtWidgets.QTableWidgetItem(harmonic))
                self.peak_table.setItem(
                    row, 1, QtWidgets.QTableWidgetItem(f"{peak[0]:.3f}"))
                sigma_item = QtWidgets.QTableWidgetItem("—")
                quality_item = QtWidgets.QTableWidgetItem("—")
                if self.frozen_peaks is not None:
                    frozen_peak = self.frozen_peaks[row]
                    fit = frozen_peak.get("fit")
                    if fit is not None:
                        sigma = fit["sigma"]
                        sigma_item.setText(
                            f"{sigma:.3f}" if sigma is not None else "N/D")
                    quality_item.setText(frozen_peak.get("quality", "Revisar"))
                    quality_item.setToolTip(
                        frozen_peak.get("quality_reason", ""))
                    quality_colors = {
                        "OK": (210, 245, 220),
                        "Revisar": (255, 235, 190),
                        "No ajusta": (255, 210, 210),
                    }
                    color = quality_colors.get(
                        frozen_peak.get("quality"), (235, 235, 235))
                    quality_item.setBackground(QtGui.QColor(*color))
                    if fit is not None:
                        details = (
                            f"R² = {fit['r_squared']:.4f}\n"
                            f"RMS residual / altura = "
                            f"{100 * fit['normalized_rmse']:.1f}%\n"
                            f"Asimetría residual = "
                            f"{100 * fit['asymmetry']:.1f}%\n"
                            f"Ancho de línea γ = {fit['gamma']:.3f} Hz\n"
                            f"Resolución 1/T = "
                            f"{self.frozen_spectrum[0][1] * PAD:.3f} Hz")
                        quality_item.setToolTip(
                            f"{quality_item.toolTip()}\n\n{details}")
                self.peak_table.setItem(row, 2, sigma_item)
                self.peak_table.setItem(row, 3, quality_item)

        def _export_interactive(self, csv_path):
            """Guarda FFT + solo los picos de la tabla. HTML (plotly) o PNG."""
            freq, db, amp = self._display_spectrum()
            if freq is None:
                return None
            base = os.path.splitext(csv_path)[0]
            use_db = self.scale_combo.currentIndex() == 0
            values = db if use_db else amp
            peaks, orders = self._active_peaks()
            levels = np.interp(peaks[:, 0], freq, values) if len(peaks) else []
            try:
                import plotly.graph_objects as go
            except ImportError:
                from pyqtgraph.exporters import ImageExporter
                exporter = ImageExporter(self.plot.plotItem)
                exporter.parameters()["width"] = 1600
                out = base + ".png"
                exporter.export(out)
                return out
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=freq, y=values, mode="lines", name="FFT",
                line=dict(width=1.2)))
            if len(peaks):
                fig.add_trace(go.Scatter(
                    x=peaks[:, 0], y=levels, mode="markers+text",
                    name="Picos seleccionados",
                    text=[f"n={int(o)}" if o > 0 else "" for o in orders],
                    textposition="top center",
                    marker=dict(size=9, color="red"),
                    hovertemplate="%{x:.3f} Hz<br>%{y:.2f}<extra></extra>"))
            fig.update_layout(
                template="plotly_white",
                xaxis_title="Frecuencia (Hz)",
                yaxis_title="Nivel (dB)" if use_db else "Amplitud (u.a.)",
                hovermode="x unified")
            out = base + ".html"
            fig.write_html(out, include_plotlyjs=True,
                           config={"scrollZoom": True, "displaylogo": False})
            return out
        
        def export_peak_table(self):
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Exportar tabla a CSV", "armonicos.csv",
                "Archivos CSV (*.csv)")
            if not path:
                return
            if not path.lower().endswith(".csv"):
                path += ".csv"
            headers = [
                self.peak_table.horizontalHeaderItem(column).text()
                for column in range(self.peak_table.columnCount())
            ]
            try:
                with open(path, "w", newline="", encoding="utf-8-sig") as file:
                    writer = csv.writer(file)
                    writer.writerow(headers)
                    for row in range(self.peak_table.rowCount()):
                        writer.writerow([
                            self.peak_table.item(row, column).text()
                            if self.peak_table.item(row, column) is not None
                            else ""
                            for column in range(self.peak_table.columnCount())
                        ])
            except OSError as exc:
                QtWidgets.QMessageBox.critical(
                    self, "Exportar CSV",
                    f"No se pudo guardar el archivo:\n{exc}")
                return
            try:
                extra = self._export_interactive(path)
            except Exception as exc:
                extra = None
                QtWidgets.QMessageBox.warning(
                    self, "Exportar", f"CSV guardado, pero falló el gráfico:\n{exc}")
            self.status.setText(
                f"Tabla exportada: {path}" + (f" y {extra}" if extra else ""))

        def _fit_frozen_peaks(self):
            freq, _, amplitude = self.frozen_spectrum
            power = amplitude ** 2
            resolution = (freq[1] - freq[0]) * PAD
            for peak in self.frozen_peaks:
                try:
                    fit = fit_lorentzian(freq, power, peak["freq"])
                    peak["fit"] = fit
                    peak.pop("fit_error", None)
                    peak["freq"] = fit["freq"]
                    warnings = []
                    if fit["sigma"] is None or fit["sigma"] > resolution:
                        warnings.append(
                            "Incertidumbre del centro mayor que la resolución 1/T")
                    if fit["near_edge"]:
                        warnings.append(
                            "El centro ajustado quedó cerca del borde del intervalo")
                    if fit["normalized_rmse"] > 0.15:
                        warnings.append(
                            "Residuos grandes (>15% de la altura ajustada)")
                    if (np.isfinite(fit["asymmetry"])
                            and fit["asymmetry"] > 0.15):
                        warnings.append(
                            "Residuos asimétricos (>15% de la altura)")
                    peak["quality"] = "Revisar" if warnings else "OK"
                    peak["quality_reason"] = (
                        "\n".join(warnings) if warnings
                        else "Sin alertas según los criterios orientativos.")
                except (RuntimeError, ValueError, FloatingPointError) as exc:
                    peak["fit"] = None
                    peak["fit_error"] = str(exc)
                    peak["quality"] = "No ajusta"
                    peak["quality_reason"] = f"No se pudo ajustar: {exc}"

            fitted = sorted(
                (peak for peak in self.frozen_peaks if peak.get("fit") is not None),
                key=lambda peak: peak["freq"])
            for left, right in zip(fitted, fitted[1:]):
                if right["freq"] - left["freq"] < (
                        left["fit"]["gamma"] + right["fit"]["gamma"]):
                    for peak in (left, right):
                        peak["quality"] = "Revisar"
                        reason = "Posible solapamiento con un pico vecino"
                        existing = peak["quality_reason"]
                        if reason not in existing:
                            peak["quality_reason"] = (
                                f"{existing}\n{reason}" if existing else reason)

        def _freeze_changed(self, frozen):
            if frozen and self.freq is None:
                self.freeze.setChecked(False)
                return
            if frozen:
                self.frozen_spectrum = (
                    self.freq.copy(), self.db.copy(), self.amplitude.copy())
                self.frozen_time = (
                    self.time_seconds.copy(), self.time_signal.copy())
                self.frozen_peaks = [
                    {"n": 0, "freq": float(peak[0]),
                     "level": float(peak[1])}
                    for peak in self.live_peaks]
                self._fit_frozen_peaks()
                self.curve.setData(
                    self.frozen_spectrum[0],
                    self._display_values(self.frozen_spectrum[1:]))
                self.time_curve.setData(*self.frozen_time)
                self.freeze.setText("Volver al vivo (descarta ediciones)")
                self._set_editing_enabled(True)
                self.side_tabs.setTabEnabled(1, True)
                self.side_tabs.setCurrentIndex(1)
                self.status.setText(
                    "Espectro congelado. Mueva el cursor para leer la frecuencia; "
                    "verde: sin alertas; amarillo: revisar; rojo: no ajusta. "
                    "El indicador es orientativo, no descarta picos.")
            else:
                self.frozen_peaks = None
                self.frozen_spectrum = None
                self.frozen_time = None
                self.freeze.setText("Congelar espectro (foto)")
                self._set_editing_enabled(False)
                self.side_tabs.setCurrentIndex(0)
                self.side_tabs.setTabEnabled(1, False)
                self.status.setText("Volviendo al análisis en vivo…")
            peaks, orders = self._active_peaks()
            self._draw_peaks(peaks, orders)
            self._refresh_peak_table(peaks, orders)

        def _display_values(self, spectrum):
            db, amplitude = spectrum
            return db if self.scale_combo.currentIndex() == 0 else amplitude

        def _plot_clicked(self, event):
            if event.button() != QtCore.Qt.LeftButton:
                return
            position = event.scenePos()
            view_box = self.plot.getViewBox()
            if not view_box.sceneBoundingRect().contains(position):
                return
            frequency = float(view_box.mapSceneToView(position).x())
            display_freq, _, _ = self._display_spectrum()
            if display_freq is None or len(display_freq) < 2:
                return
            if not 0 <= frequency <= display_freq[-1]:
                return
            self.cursor.setValue(frequency)
            self.status.setText(f"Cursor: {frequency:.3f} Hz")

        def add_cursor_peak(self):
            if not self.freeze.isChecked() or self.freq is None:
                return
            peak_frequency, level = self._peak_near(self.cursor.value())
            default_order = max(
                (peak["n"] for peak in self.frozen_peaks if peak["n"] > 0),
                default=0) + 1
            order, accepted = QtWidgets.QInputDialog.getInt(
                self, "Agregar armónico",
                f"Pico detectado en {peak_frequency:.3f} Hz. Número de armónico:",
                default_order, 1, 999)
            if accepted:
                self._add_manual_peak(peak_frequency, order, level)

        def _peak_near(self, frequency):
            display_freq, db, _ = self._display_spectrum()
            bin_width = display_freq[1] - display_freq[0]
            low = max(1, int(np.searchsorted(display_freq, frequency - 25)))
            high = min(
                len(display_freq) - 1,
                int(np.searchsorted(display_freq, frequency + 25)))
            if high <= low:
                index = int(np.clip(
                    np.searchsorted(display_freq, frequency), 1,
                    len(display_freq) - 2))
            else:
                index = low + int(np.argmax(db[low:high]))
            left, center, right = db[index - 1:index + 2]
            denominator = left - 2 * center + right
            offset = (
                0.5 * (left - right) / denominator
                if denominator != 0 else 0.0)
            offset = float(np.clip(offset, -1, 1))
            peak_frequency = float(display_freq[index] + offset * bin_width)
            level = float(center - 0.25 * (left - right) * offset)
            return peak_frequency, level

        def _add_manual_peak(self, frequency, order, level=None):
            if level is None:
                index = int(np.argmin(np.abs(self.freq - frequency)))
                level = float(self.db[index])
            self.frozen_peaks.append({
                "n": int(order), "freq": float(frequency), "level": float(level)})
            self._refresh_frozen_view()

        def add_peak_dialog(self):
            if not self.freeze.isChecked():
                return
            current_range = self.plot.getViewBox().viewRange()[0]
            frequency, accepted = QtWidgets.QInputDialog.getDouble(
                self, "Agregar pico", "Frecuencia (Hz):",
                float(sum(current_range) / 2), 0.01, FS / 2, 3)
            if not accepted:
                return
            order, accepted = QtWidgets.QInputDialog.getInt(
                self, "Agregar pico", "Número de armónico:", 1, 1, 999)
            if accepted:
                peak_frequency, level = self._peak_near(frequency)
                self._add_manual_peak(peak_frequency, order, level)

        def edit_selected_peak(self):
            if not self.freeze.isChecked():
                return
            row = self.peak_table.currentRow()
            if not 0 <= row < len(self.frozen_peaks):
                return
            peak = self.frozen_peaks[row]
            order, accepted = QtWidgets.QInputDialog.getInt(
                self, "Editar armónico", "Número de armónico:",
                max(1, peak["n"]), 1, 999)
            if not accepted:
                return
            frequency, accepted = QtWidgets.QInputDialog.getDouble(
                self, "Editar frecuencia", "Frecuencia (Hz):",
                peak["freq"], 0.01, FS / 2, 3)
            if not accepted:
                return
            peak["n"] = order
            peak["freq"] = frequency
            index = int(np.argmin(np.abs(self.freq - frequency)))
            peak["level"] = float(self.db[index])
            self._refresh_frozen_view()
            self.peak_table.selectRow(row)

        def remove_selected_peak(self):
            if not self.freeze.isChecked():
                return
            row = self.peak_table.currentRow()
            if 0 <= row < len(self.frozen_peaks):
                self.frozen_peaks.pop(row)
                self._refresh_frozen_view()

        def number_next_peak(self):
            if not self.freeze.isChecked() or not self.frozen_peaks:
                return
            row = self.peak_table.currentRow()
            if not 0 <= row < len(self.frozen_peaks):
                return
            used = [p["n"] for i, p in enumerate(self.frozen_peaks) if i != row]
            self.frozen_peaks[row]["n"] = max(used, default=0) + 1
            self._refresh_frozen_view()
            self.peak_table.selectRow(row)

        def clear_numbering(self):
            if not self.freeze.isChecked() or not self.frozen_peaks:
                return
            for peak in self.frozen_peaks:
                peak["n"] = 0
            self._refresh_frozen_view()

        def remove_unnumbered(self):
            if not self.freeze.isChecked() or not self.frozen_peaks:
                return
            before = len(self.frozen_peaks)
            self.frozen_peaks = [p for p in self.frozen_peaks if p["n"] > 0]
            self._refresh_frozen_view()
            self.status.setText(
                f"Se quitaron {before - len(self.frozen_peaks)} picos sin numerar.")

        def _refresh_frozen_view(self):
            self._fit_frozen_peaks()
            peaks, orders = self._active_peaks()
            self._draw_peaks(peaks, orders)
            self._refresh_peak_table(peaks, orders)
            self.status.setText(
                f"Espectro congelado · {len(peaks)} picos · "
                "haga clic cerca de otro pico para agregarlo.")

        def closeEvent(self, event):
            if self.source is not None:
                self.source.stop()
            super().closeEvent(event)

    return pg, QtWidgets, MainWindow


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--device", type=int, default=None)
    args = parser.parse_args()
    if args.list:
        import sounddevice as sd
        print(sd.query_devices())
        return
    pg, _, main_window = build_gui_classes()
    app = pg.mkQApp("Analizador FFT")
    window = main_window(demo=args.demo, device=args.device)
    window.show()
    sys.exit(app.exec() if hasattr(app, "exec") else app.exec_())


if __name__ == "__main__":
    main()
