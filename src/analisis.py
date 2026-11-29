"""Análisis adicionales del modelo: qué variables pesan, cómo cae el xG con la distancia y suerte contra definición.

- Importancia por grupos: en el conjunto de prueba se baraja un grupo de variables a la vez (las mismas
  permutaciones para todos los grupos) y se mide cuánto empeora el log loss.
- Curva por distancia: xG medio de cada modelo y tasa de gol observada, por tramos de distancia.
- Suerte o definición: si cada tiro fuera gol con la probabilidad del modelo, ¿qué tan raro sería el número de
  goles de cada equipo y jugador? Se simula la distribución (Poisson-binomial) y se reporta la probabilidad de un
  resultado igual o más extremo, de una cola, en la dirección observada.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

YARDA_A_METRO = 0.9144
GRUPOS = {
    "geometria": ["distancia", "angulo"],
    "cuerpo_y_tecnica": ["cabeza", "pie_o_otro", "tecnica", "de_primera"],
    "contexto_de_la_jugada": ["tipo", "jugada", "bajo_presion", "tras_regate", "mano_a_mano"],
    "rivales_y_arquero": ["defensores_en_cono", "rival_mas_cercano", "arquero_dist_arco", "arquero_en_cono"],
}
TRAMOS_M = [0, 6, 9, 12, 15, 20, 25, 30, 60]


def importancia_por_grupos(modelo, X: pd.DataFrame, y: np.ndarray, semilla: int, reps: int = 30) -> list[dict]:
    base = log_loss(y, modelo.predict_proba(X)[:, 1])
    rng = np.random.default_rng(semilla)
    perms = [rng.permutation(len(X)) for _ in range(reps)]
    filas = []
    for g, cols in GRUPOS.items():
        sube = []
        for p in perms:
            Xp = X.copy()
            Xp[cols] = X[cols].iloc[p].to_numpy()
            sube.append(log_loss(y, modelo.predict_proba(Xp)[:, 1]) - base)
        filas.append({"grupo": g, "aumento_log_loss": round(float(np.mean(sube)), 5),
                      "min": round(float(np.min(sube)), 5), "max": round(float(np.max(sube)), 5)})
    return sorted(filas, key=lambda f: -f["aumento_log_loss"])


def curva_distancia(dist_yardas, y, preds: dict) -> list[dict]:
    m = np.asarray(dist_yardas) * YARDA_A_METRO
    t = pd.DataFrame({"tramo": pd.cut(m, TRAMOS_M, right=False), "gol": y, **preds})
    g = t.groupby("tramo", observed=True)
    out = []
    for tramo, d in g:
        out.append({"desde_m": int(tramo.left), "hasta_m": int(tramo.right), "tiros": int(len(d)), "observado": round(float(d.gol.mean()), 4),
                    **{k: round(float(d[k].mean()), 4) for k in preds}})
    return out


def rareza(xg: np.ndarray, goles: int, sims: np.ndarray) -> float:
    """Probabilidad, bajo el modelo, de un total igual o más alejado de lo esperado en la misma dirección."""
    return float((sims <= goles).mean() if goles < xg.sum() else (sims >= goles).mean())


def suerte_o_definicion(df: pd.DataFrame, semilla: int, n: int = 20000, min_tiros: int = 30) -> dict:
    rng = np.random.default_rng(semilla)

    def simular(p):
        return (rng.random((n, len(p))) < p).sum(1)

    def fila(nombre, d):
        p = d.xg.to_numpy()
        s = simular(p)
        g = int(d.gol.sum())
        return {"nombre": nombre, "tiros": int(len(d)), "goles": g, "xg": round(float(p.sum()), 2), "dif": round(g - float(p.sum()), 2),
                "rango90": [int(np.quantile(s, 0.05)), int(np.quantile(s, 0.95))], "p_una_cola": round(rareza(p, g, s), 4)}

    equipos = [fila(e, d) for e, d in df.groupby("equipo")]
    jugadores = [fila(j, d) for j, d in df.groupby("jugador") if len(d) >= min_tiros]
    fuera = lambda xs: sum(not (f["rango90"][0] <= f["goles"] <= f["rango90"][1]) for f in xs)
    return {"simulaciones": n, "min_tiros_jugador": min_tiros,
            "equipos": sorted(equipos, key=lambda f: f["dif"]), "equipos_fuera_del_rango90": fuera(equipos),
            "jugadores_evaluados": len(jugadores), "jugadores_fuera_del_rango90": fuera(jugadores),
            "jugadores_extremos": sorted(jugadores, key=lambda f: f["p_una_cola"])[:8],
            "arsenal_jugadores": sorted([f for f in jugadores if (df[df.jugador == f["nombre"]].equipo == "Arsenal").all()], key=lambda f: -f["xg"])}
