import numpy as np
import pandas as pd

from src import analisis, modelo


def test_rareza_mira_la_cola_correcta():
    xg = np.full(100, 0.1)  # esperado: 10 goles
    sims = np.random.default_rng(0).binomial(100, 0.1, 20000)
    assert analisis.rareza(xg, 3, sims) < 0.05   # muy pocos goles: cola izquierda
    assert analisis.rareza(xg, 18, sims) < 0.05  # muchos goles: cola derecha
    assert analisis.rareza(xg, 10, sims) > 0.4


def test_suerte_con_datos_simulados_bajo_el_modelo():
    rng = np.random.default_rng(1)
    n = 6000
    p = rng.uniform(0.02, 0.4, n)
    df = pd.DataFrame({"xg": p, "gol": rng.random(n) < p, "equipo": rng.choice(list("ABCDEFGHIJ"), n),
                       "jugador": rng.choice([f"j{i}" for i in range(60)], n)})
    r = analisis.suerte_o_definicion(df, semilla=2, n=4000)
    # Si los goles salen del propio modelo, cerca del 10 % de los jugadores queda fuera del rango del 90 %.
    assert r["jugadores_fuera_del_rango90"] <= 15
    assert r["equipos_fuera_del_rango90"] <= 4


def test_curva_distancia_usa_metros():
    yardas = np.array([5.0, 5.0, 30.0])  # 4,6 m y 27,4 m
    c = analisis.curva_distancia(yardas, np.array([1, 0, 0]), {"m": np.array([0.5, 0.5, 0.02])})
    assert [f["desde_m"] for f in c] == [0, 25]
    assert c[0]["observado"] == 0.5 and c[0]["tiros"] == 2


def _tiros_sinteticos(n=3000, semilla=3):
    """Tiros con todas las columnas del modelo; solo la distancia y el cabezazo cambian la probabilidad de gol."""
    rng = np.random.default_rng(semilla)
    d = pd.DataFrame({
        "distancia": rng.uniform(3, 35, n), "angulo": rng.uniform(0.1, 1.2, n),
        "defensores_en_cono": rng.integers(0, 4, n), "rival_mas_cercano": rng.uniform(0.5, 6, n),
        "arquero_dist_arco": rng.uniform(0, 5, n),
        **{c: rng.random(n) < 0.3 for c in modelo.BOOL},
        "pie_o_otro": rng.choice(["Derecho", "Izquierdo", "Otro"], n), "tecnica": rng.choice(["Normal", "Volea"], n),
        "tipo": rng.choice(["Juego abierto", "Tiro libre"], n), "jugada": rng.choice(["Pase", "Rebote", "Centro"], n),
    })
    logito = 1.0 - 0.15 * d.distancia - 0.8 * d.cabeza
    y = rng.binomial(1, 1 / (1 + np.exp(-logito)))
    return modelo.preparar(d), y


def test_importancia_por_grupos_ubica_primero_a_la_geometria():
    X, y = _tiros_sinteticos()
    m = modelo.gbm().fit(X.iloc[:2000], y[:2000])
    imp = analisis.importancia_por_grupos(m, X.iloc[2000:], y[2000:], semilla=1, reps=10)
    assert [f["grupo"] for f in imp][0] == "geometria"
    assert {f["grupo"] for f in imp} == set(analisis.GRUPOS)
    assert all(f["min"] <= f["aumento_log_loss"] <= f["max"] for f in imp)
    assert [f["aumento_log_loss"] for f in imp] == sorted((f["aumento_log_loss"] for f in imp), reverse=True)
    # Barajar variables que no influyen apenas cambia el log loss.
    nada = {f["grupo"]: f["aumento_log_loss"] for f in imp}
    assert abs(nada["rivales_y_arquero"]) < 0.25 * nada["geometria"]


def test_importancia_por_grupos_no_modifica_los_datos():
    X, y = _tiros_sinteticos(n=600)
    copia = X.copy()
    m = modelo.gbm().fit(X, y)
    analisis.importancia_por_grupos(m, X, y, semilla=1, reps=2)
    pd.testing.assert_frame_equal(X, copia)


def test_los_grupos_cubren_cada_variable_del_modelo_una_vez():
    todas = [c for cols in analisis.GRUPOS.values() for c in cols]
    assert sorted(todas) == sorted(modelo.NUM + modelo.BOOL + modelo.CAT)
