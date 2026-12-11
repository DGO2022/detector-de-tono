# 🎙️ Detector de tono de voz

Escucha cómo habla una persona y estima si suena **molesta 😠, alegre 😄, tranquila 😐 o triste 😢**.
Además da un **nivel de enojo de 0 a 100** y marca una **alerta** cuando pasa de 60, pensado para avisar
(por ejemplo, al celular) cuando un audio llega con tono enojado.

No analiza *lo que se dice*, sino *cómo se dice*: tono, energía y ritmo de la voz.

## Cómo funciona

1. El audio se pasa a mono y a 16 kHz.
2. Se corta en trozos de 4 segundos.
3. Cada trozo pasa por un modelo abierto de reconocimiento de emociones en la voz
   ([`superb/wav2vec2-base-superb-er`](https://huggingface.co/superb/wav2vec2-base-superb-er), wav2vec 2.0).
4. Se promedian los trozos y se calcula el nivel de enojo:
   `85 % probabilidad de enojo + 15 % volumen de la voz`.

```
audio ──► mono 16 kHz ──► trozos de 4 s ──► modelo ──► promedio ──► tono + nivel de enojo + alerta
```

## Instalación

Requiere Python 3.10 o superior.

```bash
git clone https://github.com/DGO2022/detector-de-tono.git
cd detector-de-tono
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

La primera vez que se usa, el modelo se descarga solo (unos 360 MB) y queda guardado.

## Uso

### 1. Demo web (la más fácil)

```bash
python app.py
```

Abre http://127.0.0.1:7860, presiona el micrófono, habla unos segundos y mira el resultado.
También puedes subir un audio.

### 2. Consola con un archivo

```bash
python -m detector_tono grabacion.wav
```

```
Tono: MOLESTO 😠
  molesto     70.0% ██████████████
  tranquilo   30.0% ██████
  alegre       0.0%
  triste       0.0%
Nivel de enojo: 74/100  ⚠️  ALERTA
```

### 3. Consola grabando del micrófono

```bash
python -m detector_tono --microfono 5      # graba 5 segundos
```

### 4. Salida JSON (para conectarlo a otras apps)

```bash
python -m detector_tono grabacion.wav --json
```

```json
{"tono": "molesto", "puntajes": {"molesto": 70.0, "alegre": 0.0, "tranquilo": 30.0, "triste": 0.0}, "nivel_enojo": 74, "alerta": true, "intensidad": 0.21}
```

### 5. Desde tu propio código

```python
from detector_tono import audio, analizar_audio
from detector_tono.modelo import clasificador

resultado = analizar_audio(audio.cargar("grabacion.wav"), clasificador)
print(resultado.tono, resultado.nivel_enojo, resultado.alerta)
```

## Pruebas

Las pruebas no descargan el modelo (usan un clasificador falso), así que corren en segundos:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

GitHub Actions las corre en cada push.

## Estructura

```
detector_tono/
  audio.py      carga, mono, 16 kHz, trozos y volumen
  tono.py       traduce el modelo a tonos en español y calcula el nivel de enojo
  modelo.py     carga el modelo de Hugging Face
  __main__.py   uso por consola
app.py          demo web con Gradio
tests/          pruebas con pytest
```

## Limitaciones (léelas antes de confiar en el resultado)

- El modelo se entrenó con voces actuadas en **inglés** (IEMOCAP). Como mide el tono y no las palabras,
  funciona con español, pero con menos precisión. Tómalo como una estimación, no como un diagnóstico.
- Reconoce 4 emociones: enojo, alegría, neutral y tristeza. No detecta sarcasmo, miedo ni sorpresa.
- El ruido de fondo y los micrófonos malos bajan la precisión. Lo ideal son 3 a 10 segundos de voz clara.
- El volumen depende del micrófono, por eso solo pesa el 15 % del nivel de enojo.

## Próximos pasos

- Exponerlo como API (FastAPI) para que una app de Android envíe notas de voz y reciba la alerta.
- Afinar el modelo con audios en español (por ejemplo, el corpus EmoMatchSpanishDB).
- Ajustar el umbral de alerta según cada persona.
