"""Carga y preparación del audio (mono, 16 kHz, en trozos)."""

from __future__ import annotations

import numpy as np

FRECUENCIA = 16_000  # el modelo espera audio a 16 kHz


def a_mono(senal: np.ndarray) -> np.ndarray:
    """Convierte audio estéreo (muestras, canales) a mono."""
    senal = np.asarray(senal, dtype=np.float32)
    if senal.ndim == 2:
        senal = senal.mean(axis=1)
    return senal


def remuestrear(senal: np.ndarray, origen: int, destino: int = FRECUENCIA) -> np.ndarray:
    """Cambia la frecuencia de muestreo con interpolación lineal."""
    senal = np.asarray(senal, dtype=np.float32)
    if origen == destino or senal.size == 0:
        return senal
    duracion = senal.size / origen
    n_destino = max(1, int(round(duracion * destino)))
    x_origen = np.linspace(0.0, duracion, num=senal.size, endpoint=False)
    x_destino = np.linspace(0.0, duracion, num=n_destino, endpoint=False)
    return np.interp(x_destino, x_origen, senal).astype(np.float32)


def normalizar(senal: np.ndarray) -> np.ndarray:
    """Lleva el volumen máximo a 1.0 sin dividir entre cero."""
    pico = float(np.max(np.abs(senal))) if senal.size else 0.0
    return senal / pico if pico > 0 else senal


def preparar(senal: np.ndarray, frecuencia: int) -> np.ndarray:
    """Mono + 16 kHz. No se normaliza para conservar el volumen real (el modelo normaliza solo)."""
    return remuestrear(a_mono(senal), frecuencia)


def cargar(ruta: str) -> np.ndarray:
    """Lee un archivo de audio (wav, flac, ogg) y lo deja listo para el modelo."""
    import soundfile as sf

    senal, frecuencia = sf.read(ruta, dtype="float32", always_2d=False)
    return preparar(senal, frecuencia)


def trocear(senal: np.ndarray, segundos: float = 4.0, frecuencia: int = FRECUENCIA,
            minimo: float = 1.0) -> list[np.ndarray]:
    """Divide el audio en trozos de `segundos`. Descarta el último si dura menos de `minimo`."""
    tam = int(segundos * frecuencia)
    if tam <= 0:
        raise ValueError("segundos debe ser mayor que 0")
    trozos = [senal[i:i + tam] for i in range(0, len(senal), tam)]
    if len(trozos) > 1 and len(trozos[-1]) < minimo * frecuencia:
        trozos.pop()
    return [t for t in trozos if len(t) > 0]


def intensidad(senal: np.ndarray) -> float:
    """Volumen medio (RMS) de 0 a 1. Sirve para saber si la persona habla fuerte."""
    if senal.size == 0:
        return 0.0
    return float(min(1.0, np.sqrt(np.mean(np.square(senal)))))
