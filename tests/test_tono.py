import numpy as np
import pytest

from detector_tono.tono import analizar_audio, resumir, traducir


def falso(puntajes):
    """Clasificador de prueba que siempre responde lo mismo (sin descargar el modelo)."""
    return lambda _senal: [{"label": k, "score": v} for k, v in puntajes.items()]


def test_traducir_etiquetas_a_espanol():
    p = traducir([{"label": "ang", "score": 0.6}, {"label": "neu", "score": 0.4}])
    assert p["molesto"] == pytest.approx(0.6)
    assert p["tranquilo"] == pytest.approx(0.4)
    assert p["alegre"] == 0 and p["triste"] == 0


def test_traducir_acepta_etiquetas_largas_y_mayusculas():
    p = traducir([{"label": "Happy", "score": 1.0}])
    assert p["alegre"] == pytest.approx(1.0)


def test_traducir_ignora_desconocidas_y_reparte_si_no_hay_nada():
    p = traducir([{"label": "xyz", "score": 1.0}])
    assert all(v == pytest.approx(0.25) for v in p.values())


def test_voz_enojada_dispara_alerta():
    senal = np.full(16_000 * 3, 0.4, dtype=np.float32)
    r = analizar_audio(senal, falso({"ang": 0.9, "neu": 0.05, "hap": 0.03, "sad": 0.02}))
    assert r.tono == "molesto"
    assert r.alerta
    assert r.nivel_enojo >= 80


def test_voz_alegre_no_alerta():
    senal = np.full(16_000 * 3, 0.1, dtype=np.float32)
    r = analizar_audio(senal, falso({"hap": 0.8, "neu": 0.2}))
    assert r.tono == "alegre"
    assert not r.alerta
    assert r.puntajes["alegre"] == 80.0


def test_resumen_promedia_trozos():
    trozos = [
        {"molesto": 1.0, "alegre": 0.0, "tranquilo": 0.0, "triste": 0.0},
        {"molesto": 0.0, "alegre": 0.0, "tranquilo": 1.0, "triste": 0.0},
        {"molesto": 0.0, "alegre": 0.0, "tranquilo": 1.0, "triste": 0.0},
    ]
    r = resumir(trozos)
    assert r.tono == "tranquilo"
    assert r.puntajes["molesto"] == pytest.approx(33.3, abs=0.1)


def test_resumen_sin_audio():
    with pytest.raises(ValueError):
        resumir([])


def test_texto_legible():
    r = resumir([{"molesto": 0.7, "alegre": 0.1, "tranquilo": 0.1, "triste": 0.1}], volumen=0.5)
    assert "MOLESTO" in r.texto()
    assert "Nivel de enojo" in r.texto()
