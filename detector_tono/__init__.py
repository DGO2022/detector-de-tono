"""Detector de tono de voz: estima si una persona suena molesta, alegre, tranquila o triste."""

from .tono import Resultado, analizar_audio, resumir

__all__ = ["Resultado", "analizar_audio", "resumir"]
__version__ = "0.1.0"
