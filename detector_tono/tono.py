"""Lógica del detector: convierte las predicciones del modelo en un tono entendible."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

from . import audio

# Etiquetas del modelo superb/wav2vec2-base-superb-er -> tono en español
ETIQUETAS = {
    "ang": "molesto",
    "hap": "alegre",
    "neu": "tranquilo",
    "sad": "triste",
}
TONOS = ("molesto", "alegre", "tranquilo", "triste")
EMOJI = {"molesto": "😠", "alegre": "😄", "tranquilo": "😐", "triste": "😢"}

# Una función que recibe audio (16 kHz) y devuelve [{"label": ..., "score": ...}, ...]
Clasificador = Callable[[np.ndarray], list[dict]]


@dataclass
class Resultado:
    tono: str                      # tono dominante
    puntajes: dict[str, float]     # porcentaje 0-100 por tono
    nivel_enojo: int               # 0-100, combina enojo y volumen
    intensidad: float              # volumen medio 0-1
    trozos: list[dict[str, float]] = field(default_factory=list)

    @property
    def alerta(self) -> bool:
        """True si conviene avisar (por ejemplo, al celular)."""
        return self.nivel_enojo >= 60

    def texto(self) -> str:
        lineas = [f"Tono: {self.tono.upper()} {EMOJI[self.tono]}"]
        for tono in sorted(self.puntajes, key=self.puntajes.get, reverse=True):
            barra = "█" * int(self.puntajes[tono] // 5)
            lineas.append(f"  {tono:<10} {self.puntajes[tono]:5.1f}% {barra}")
        lineas.append(f"Nivel de enojo: {self.nivel_enojo}/100"
                      + ("  ⚠️  ALERTA" if self.alerta else ""))
        return "\n".join(lineas)


def traducir(predicciones: Iterable[dict]) -> dict[str, float]:
    """Pasa las etiquetas del modelo a tonos en español (probabilidades 0-1 que suman 1)."""
    puntajes = {t: 0.0 for t in TONOS}
    for p in predicciones:
        tono = ETIQUETAS.get(str(p["label"]).lower()[:3])
        if tono:
            puntajes[tono] += float(p["score"])
    total = sum(puntajes.values())
    if total <= 0:
        return {t: 1.0 / len(TONOS) for t in TONOS}
    return {t: v / total for t, v in puntajes.items()}


def resumir(por_trozo: list[dict[str, float]], volumen: float = 0.0) -> Resultado:
    """Promedia los trozos y calcula el tono dominante y el nivel de enojo."""
    if not por_trozo:
        raise ValueError("No hay audio para analizar")
    promedio = {t: float(np.mean([p[t] for p in por_trozo])) for t in TONOS}
    tono = max(promedio, key=promedio.get)
    # El enojo pesa 85 %; hablar fuerte suma hasta 15 puntos.
    nivel = round(100 * (0.85 * promedio["molesto"] + 0.15 * min(1.0, volumen * 3)))
    return Resultado(
        tono=tono,
        puntajes={t: round(v * 100, 1) for t, v in promedio.items()},
        nivel_enojo=int(max(0, min(100, nivel))),
        intensidad=round(volumen, 3),
        trozos=por_trozo,
    )


def analizar_audio(senal: np.ndarray, clasificador: Clasificador,
                   segundos: float = 4.0) -> Resultado:
    """Analiza audio ya preparado (mono, 16 kHz) trozo por trozo."""
    trozos = audio.trocear(senal, segundos)
    por_trozo = [traducir(clasificador(t)) for t in trozos]
    return resumir(por_trozo, audio.intensidad(senal))
