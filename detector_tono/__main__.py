"""Uso por consola:

    python -m detector_tono grabacion.wav
    python -m detector_tono --microfono 5
"""

from __future__ import annotations

import argparse
import json
import sys

from . import audio
from .tono import analizar_audio


def grabar(segundos: float):
    import sounddevice as sd

    print(f"🎙️  Grabando {segundos:g} s... habla ahora.", file=sys.stderr)
    datos = sd.rec(int(segundos * audio.FRECUENCIA), samplerate=audio.FRECUENCIA,
                   channels=1, dtype="float32")
    sd.wait()
    return audio.preparar(datos, audio.FRECUENCIA)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="detector_tono",
                                description="Detecta si una voz suena molesta, alegre, tranquila o triste.")
    p.add_argument("archivo", nargs="?", help="Archivo de audio (wav, flac, ogg)")
    p.add_argument("--microfono", type=float, metavar="SEG", help="Graba del micrófono N segundos")
    p.add_argument("--json", action="store_true", help="Imprime el resultado en JSON")
    args = p.parse_args(argv)

    if args.microfono:
        senal = grabar(args.microfono)
    elif args.archivo:
        senal = audio.cargar(args.archivo)
    else:
        p.error("indica un archivo o usa --microfono")

    from .modelo import clasificador

    r = analizar_audio(senal, clasificador)
    if args.json:
        print(json.dumps({"tono": r.tono, "puntajes": r.puntajes, "nivel_enojo": r.nivel_enojo,
                          "alerta": r.alerta, "intensidad": r.intensidad}, ensure_ascii=False))
    else:
        print(r.texto())
    return 0


if __name__ == "__main__":
    sys.exit(main())
