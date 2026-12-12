"""Pruebas de las funciones de evaluación de src/modelo.py con datos simulados cuya respuesta se conoce."""
import numpy as np
import pandas as pd
import pytest

from src import modelo


def simulados(n=4000, partidos=200, semilla=0):
    """Tiros cuya probabilidad real de gol es p: un modelo que predice p está bien calibrado por construcción."""
    rng = np.random.default_rng(semilla)
    p = rng.beta(1.2, 9, n)
    y = rng.binomial(1, p)
    grupos = rng.integers(0, partidos, n)
    return y, p, grupos


def test_diferencia_bootstrap_es_cero_contra_si_mismo():
    y, p, g = simulados()
    r = modelo.diferencia_bootstrap(y, p, p, g, reps=200)
    assert r["diferencia"] == 0 and r["ic95"] == [0, 0]


def test_diferencia_bootstrap_favorece_al_modelo_real_y_su_intervalo_cubre_la_media():
    y, p, g = simulados()
    constante = np.full_like(p, y.mean())
    r = modelo.diferencia_bootstrap(y, p, constante, g, reps=500)
    # a menos b < 0: el modelo que conoce la probabilidad real tiene menor log loss
    assert r["diferencia"] < 0
    assert r["ic95"][0] < r["diferencia"] < r["ic95"][1] < 0
    # coincide con la diferencia de log loss que calcula scikit-learn
    dif = modelo.metricas(y, p)["log_loss"] - modelo.metricas(y, constante)["log_loss"]
    assert r["diferencia"] == pytest.approx(dif, abs=1e-12)


def test_diferencia_bootstrap_no_se_rompe_con_probabilidades_extremas():
    y = np.array([1, 0, 1, 0])
    r = modelo.diferencia_bootstrap(y, np.array([0.0, 1.0, 0.5, 0.5]), np.full(4, 0.5), np.array([1, 1, 2, 2]), reps=50)
    assert np.isfinite(r["diferencia"]) and all(np.isfinite(r["ic95"]))


def test_calibracion_de_un_modelo_correcto():
    y, p, _ = simulados(n=20000)
    tabla = modelo.calibracion(y, p)
    assert len(tabla) == 8 and sum(f["tiros"] for f in tabla) == 20000
    predicho = [f["predicho"] for f in tabla]
    assert predicho == sorted(predicho)
    for f in tabla:   # el error estándar de cada cubo es menor que 0,01
        assert f["observado"] == pytest.approx(f["predicho"], abs=0.03)


def test_calibracion_junta_cubos_repetidos():
    p = np.r_[np.full(50, 0.1), np.full(50, 0.4)]
    tabla = modelo.calibracion(np.r_[np.zeros(45), np.ones(5), np.zeros(30), np.ones(20)], p)
    assert [(f["predicho"], f["observado"], f["tiros"]) for f in tabla] == [(0.1, 0.1, 50), (0.4, 0.4, 50)]


def test_metricas_de_referencia():
    y = np.array([0, 0, 1, 1])
    m = modelo.metricas(y, np.array([0.1, 0.4, 0.35, 0.8]))
    assert m["auc"] == 0.75
    assert m["brier"] == pytest.approx((0.01 + 0.16 + 0.4225 + 0.04) / 4)
    assert m["log_loss"] == pytest.approx(-np.mean(np.log([0.9, 0.6, 0.35, 0.8])))


def test_preparar_convierte_tipos_sin_tocar_el_original():
    fila = {**{c: 1.5 for c in modelo.NUM}, **{c: True for c in modelo.BOOL}, **{c: "x" for c in modelo.CAT},
            "gol": True, "xg_statsbomb": 0.2}
    df = pd.DataFrame([fila, {**fila, "cabeza": False}])
    X = modelo.preparar(df)
    assert list(X.columns) == modelo.NUM + modelo.BOOL + modelo.CAT   # nada posterior al remate
    assert X.cabeza.tolist() == [1, 0]
    assert all(isinstance(X[c].dtype, pd.CategoricalDtype) for c in modelo.CAT)
    assert df.cabeza.dtype == bool


def test_publicable_quita_el_ruido_del_ultimo_digito():
    """Dos corridas que difieren solo en el último bit de un cuantil deben publicar el mismo archivo."""
    a = {"diferencia": -0.0094105221876273, "ic95": [-0.017637613639458972, -0.00045944525410758914], "n": 3}
    b = {"diferencia": -0.0094105221876273, "ic95": [-0.017637613639458975, -0.00045944525410759185], "n": 3}
    assert a != b
    assert modelo.publicable(a) == modelo.publicable(b) == {"diferencia": -0.009411, "ic95": [-0.017638, -0.000459], "n": 3}
    rng = np.random.default_rng(5)
    y, g = rng.integers(0, 2, 400), np.repeat(np.arange(40), 10)
    p = np.clip(0.5 + 0.2 * (y - 0.5) + rng.normal(0, 0.05, 400), 0.01, 0.99)
    r = modelo.publicable(modelo.diferencia_bootstrap(y, p, np.full(400, 0.5), g, reps=300))
    assert r["ic95"][0] < r["diferencia"] < r["ic95"][1]
