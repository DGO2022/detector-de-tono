"""Carga del modelo abierto de reconocimiento de emociones en la voz."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

MODELO = "superb/wav2vec2-base-superb-er"


@lru_cache(maxsize=1)
def _pipeline(nombre: str = MODELO):
    from transformers import pipeline

    return pipeline("audio-classification", model=nombre)


def clasificador(senal: np.ndarray) -> list[dict]:
    """Clasifica un trozo de audio a 16 kHz. La primera vez descarga el modelo (~360 MB)."""
    return _pipeline()({"raw": senal, "sampling_rate": 16_000}, top_k=None)
