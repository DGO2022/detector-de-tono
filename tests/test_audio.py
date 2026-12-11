import numpy as np
import pytest

from detector_tono import audio


def test_estereo_a_mono():
    estereo = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    assert audio.a_mono(estereo).tolist() == [0.5, 0.5]


def test_remuestrear_cambia_largo():
    un_segundo = np.zeros(44_100, dtype=np.float32)
    assert len(audio.remuestrear(un_segundo, 44_100)) == 16_000


def test_remuestrear_misma_frecuencia_no_cambia():
    s = np.arange(10, dtype=np.float32)
    assert np.array_equal(audio.remuestrear(s, 16_000), s)


def test_normalizar_silencio_no_falla():
    assert np.array_equal(audio.normalizar(np.zeros(5)), np.zeros(5))


def test_trocear_descarta_final_muy_corto():
    ocho_segundos_y_medio = np.zeros(int(8.5 * 16_000))
    trozos = audio.trocear(ocho_segundos_y_medio, segundos=4)
    assert [len(t) for t in trozos] == [64_000, 64_000]


def test_trocear_conserva_final_largo():
    diez_segundos_y_medio = np.zeros(int(10.5 * 16_000))
    trozos = audio.trocear(diez_segundos_y_medio, segundos=4)
    assert [len(t) for t in trozos] == [64_000, 64_000, 40_000]


def test_trocear_audio_corto_se_conserva():
    medio_segundo = np.zeros(8_000)
    assert len(audio.trocear(medio_segundo)) == 1


def test_trocear_segundos_invalidos():
    with pytest.raises(ValueError):
        audio.trocear(np.zeros(10), segundos=0)


def test_intensidad():
    assert audio.intensidad(np.zeros(100)) == 0.0
    assert audio.intensidad(np.ones(100)) == pytest.approx(1.0)


def test_preparar_conserva_volumen():
    bajo = np.full((44_100, 2), 0.1, dtype=np.float32)
    assert audio.intensidad(audio.preparar(bajo, 44_100)) == pytest.approx(0.1, abs=1e-3)
