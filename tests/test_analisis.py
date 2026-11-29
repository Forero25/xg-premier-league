import numpy as np
import pandas as pd

from src import analisis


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
