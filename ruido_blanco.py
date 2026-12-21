import numpy as np
import sounddevice as sd
import time

# 1. Configuración
fs = 44100       # Frecuencia de muestreo estándar
duration = 30.0  # Duración del buffer en segundos (amplio para cualquier medición)

print("Generando buffer de ruido blanco continuo...")
samples = int(fs * duration)

# Generamos el ruido blanco gaussiano una sola vez en la memoria
noise = np.random.normal(0, 0.2, (samples, 1))

# Normalizamos para evitar saturación
noise = noise / np.max(np.abs(noise)) * 0.3

print("Reproduciendo en bucle continuo a nivel de hardware (sin cortes)...")
print("Presiona Ctrl+C para detener.")

# 2. Reproducción con loop=True (repite el buffer a nivel de driver sin pasar por Python)
sd.play(noise, samplerate=fs, loop=True)

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    sd.stop()
    print("\nReproducción detenida.")