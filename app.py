"""Demo web: graba tu voz en el navegador y mira el tono detectado.

    python app.py   ->  abre http://127.0.0.1:7860
"""

import gradio as gr

from detector_tono import audio
from detector_tono.modelo import clasificador
from detector_tono.tono import EMOJI, analizar_audio


def detectar(grabacion):
    if grabacion is None:
        return {}, "Graba o sube un audio primero."
    frecuencia, datos = grabacion
    if datos.dtype.kind == "i":  # Gradio entrega enteros de 16 bits
        datos = datos / 32768.0
    r = analizar_audio(audio.preparar(datos, frecuencia), clasificador)
    etiquetas = {f"{EMOJI[t]} {t}": v / 100 for t, v in r.puntajes.items()}
    aviso = "⚠️ Suena enojado" if r.alerta else "Sin alerta"
    return etiquetas, f"Nivel de enojo: {r.nivel_enojo}/100 — {aviso}"


demo = gr.Interface(
    fn=detectar,
    inputs=gr.Audio(sources=["microphone", "upload"], type="numpy", label="Tu voz"),
    outputs=[gr.Label(num_top_classes=4, label="Tono"), gr.Textbox(label="Resumen")],
    title="Detector de tono de voz",
    description="Habla unos segundos. El detector estima si suenas molesto, alegre, tranquilo o triste.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
