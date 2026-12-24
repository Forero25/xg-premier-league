"""Convierte los eventos de StatsBomb en una tabla de tiros con las variables del modelo.

Solo entran variables conocidas en el instante del remate. Quedan fuera el
destino del balón, el desvío y todo lo que ocurre después.
"""
import json
import math
import pathlib

import pandas as pd

RAW = pathlib.Path("data/raw")
SALIDA = pathlib.Path("data/derived/tiros.parquet")
ARCO_X, ARCO_Y, POSTE_IZQ, POSTE_DER = 120.0, 40.0, 36.0, 44.0  # cancha de 120 x 80 yardas


def distancia(x: float, y: float) -> float:
    return math.hypot(ARCO_X - x, ARCO_Y - y)


def angulo(x: float, y: float) -> float:
    """Ángulo en radianes que abarca el arco visto desde (x, y)."""
    a = math.atan2(POSTE_DER - y, ARCO_X - x) - math.atan2(POSTE_IZQ - y, ARCO_X - x)
    return abs(a)


def en_cono(px: float, py: float, x: float, y: float) -> bool:
    """¿Está (px, py) dentro del triángulo entre el remate y los dos postes?"""
    def lado(ax, ay, bx, by, cx, cy):
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    d1 = lado(x, y, ARCO_X, POSTE_IZQ, px, py)
    d2 = lado(ARCO_X, POSTE_IZQ, ARCO_X, POSTE_DER, px, py)
    d3 = lado(ARCO_X, POSTE_DER, x, y, px, py)
    neg, pos = (d1 < 0) or (d2 < 0) or (d3 < 0), (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (neg and pos)


def variables(ev: dict) -> dict:
    x, y = ev["location"][:2]
    s = ev["shot"]
    rivales = [j for j in s.get("freeze_frame", []) if not j["teammate"]]
    arquero = next((j for j in rivales if j["position"]["name"] == "Goalkeeper"), None)
    campo = [j for j in rivales if j is not arquero]
    return {
        "distancia": distancia(x, y),
        "angulo": angulo(x, y),
        "cabeza": s["body_part"]["name"] == "Head",
        "pie_o_otro": s["body_part"]["name"],
        "tecnica": s["technique"]["name"],
        "tipo": s["type"]["name"],
        "jugada": ev["play_pattern"]["name"],
        "de_primera": bool(s.get("first_time", False)),
        "bajo_presion": bool(ev.get("under_pressure", False)),
        "mano_a_mano": bool(s.get("one_on_one", False)),
        "tras_regate": bool(s.get("follows_dribble", False)),
        "con_cuadro": "freeze_frame" in s,
        "defensores_en_cono": sum(en_cono(*j["location"], x, y) for j in campo),
        "rival_mas_cercano": min((math.hypot(j["location"][0] - x, j["location"][1] - y) for j in campo), default=float("nan")),
        "arquero_dist_arco": distancia(*arquero["location"]) if arquero else float("nan"),
        "arquero_en_cono": bool(arquero and en_cono(*arquero["location"], x, y)),
    }


def tabla(limite: int | None = None) -> pd.DataFrame:
    partidos = sorted(json.loads((RAW / "matches.json").read_bytes()), key=lambda p: (p["match_date"], p["match_id"]))[:limite]
    filas = []
    for p in partidos:
        local, visita = p["home_team"]["home_team_name"], p["away_team"]["away_team_name"]
        for ev in json.loads((RAW / "events" / f"{p['match_id']}.json").read_bytes()):
            if ev["type"]["name"] != "Shot" or ev.get("period", 1) > 4:  # sin tandas de penales
                continue
            equipo = ev["team"]["name"]
            filas.append({
                "partido": p["match_id"], "fecha": p["match_date"], "jornada": p["match_week"],
                "equipo": equipo, "rival": visita if equipo == local else local, "jugador": ev["player"]["name"],
                "gol": ev["shot"]["outcome"]["name"] == "Goal", "penal": ev["shot"]["type"]["name"] == "Penalty",
                "xg_statsbomb": ev["shot"]["statsbomb_xg"], **variables(ev),
            })
    return pd.DataFrame(filas)


if __name__ == "__main__":
    df = tabla()
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SALIDA, index=False)
    print(f"{len(df)} tiros, {int(df.gol.sum())} goles, {int(df.penal.sum())} penales, {df.partido.nunique()} partidos")
