"""Las cifras del README salen de publicado/*.json.

El CI repite el pipeline y falla si publicado/ cambia, pero nada comprobaba que el README citara esos mismos números:
si un cambio del modelo movía una métrica y se regeneraba publicado/, el texto podía quedarse con la cifra vieja.
Esta prueba cierra ese hueco.
"""
import json
import pathlib

RAIZ = pathlib.Path(__file__).resolve().parents[1]
README = (RAIZ / "README.md").read_text(encoding="utf-8")


def leer(nombre):
    return json.loads((RAIZ / "publicado" / f"{nombre}.json").read_text(encoding="utf-8"))


def co(x: float, decimales: int) -> str:
    return ("−" if x < 0 else "") + f"{abs(x):.{decimales}f}".replace(".", ",")


def miles(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def test_conjunto_de_prueba():
    md = leer("metadata")
    assert f"jornadas {md['corte_jornada'] + 1} a 38, {miles(md['tiros_prueba'])} tiros y {md['goles_prueba']} goles" in README
    assert f"Entrenamiento con las jornadas 1 a {md['corte_jornada']}" in README
    assert f"Una temporada y {miles(md['tiros_modelo'])} tiros" in README


def test_tabla_de_metricas():
    p = leer("metricas")["prueba"]
    filas = {"Tasa base (sin variables)": "tasa_base", "Logística: distancia y ángulo": "logistica",
             "Este modelo (gradient boosting)": "gradient_boosting", "StatsBomb": "statsbomb"}
    for etiqueta, clave in filas.items():
        m = p[clave]
        assert f"| {etiqueta} | {co(m['log_loss'], 4)} | {co(m['brier'], 4)} | {co(m['auc'], 4)} |" in README


def test_comparaciones_con_intervalo():
    c = leer("metricas")["comparaciones"]
    log = c["gradient_boosting_menos_logistica"]
    lo, hi = log["ic95"]
    assert f"la diferencia de log loss es {co(log['diferencia'], 4)} (IC del 95 % por remuestreo de partidos: {co(lo, 4)} a {co(hi, 4)})" in README
    assert hi < 0 and "el intervalo no toca el cero" in README
    sb = c["gradient_boosting_menos_statsbomb"]
    lo, hi = sb["ic95"]
    assert f"su log loss es {co(sb['diferencia'], 4)} mayor (IC del 95 %: {co(lo, 4)} a {co(hi, 4)})" in README
    assert lo > 0


def test_importancia_por_grupos():
    g = {x["grupo"]: x for x in leer("analisis")["importancia_por_grupos"]}
    assert (f"barajar la geometría del tiro sube el log loss en {co(g['geometria']['aumento_log_loss'], 3)}; la posición de "
            f"rivales y arquero, en {co(g['rivales_y_arquero']['aumento_log_loss'], 3)}; cuerpo y técnica, en "
            f"{co(g['cuerpo_y_tecnica']['aumento_log_loss'], 3)}; el contexto de la jugada casi nada "
            f"({co(g['contexto_de_la_jugada']['aumento_log_loss'], 3)}, y el rango de las repeticiones llega a valores negativos)") in README
    assert g["contexto_de_la_jugada"]["min"] < 0
    # el orden del texto es el orden de importancia
    assert [x["grupo"] for x in leer("analisis")["importancia_por_grupos"]] == \
        ["geometria", "rivales_y_arquero", "cuerpo_y_tecnica", "contexto_de_la_jugada"]


def test_suerte_o_definicion():
    s = leer("analisis")["suerte_o_definicion"]
    assert s["equipos_fuera_del_rango90"] == 0 and f"ninguno de los {len(s['equipos'])} equipos queda fuera" in README
    assert f"solo {s['jugadores_fuera_del_rango90']} de {s['jugadores_evaluados']} jugadores con al menos {s['min_tiros_jugador']} tiros" in README
    assert f"se simula {miles(s['simulaciones'])} veces" in README
    a = next(e for e in s["equipos"] if e["nombre"] == "Arsenal")
    lo, hi = a["rango90"]
    assert f"El Arsenal hizo {a['goles']} goles con {co(a['xg'], 1)} de xG ({co(a['dif'], 1)}), dentro de su rango ({lo} a {hi})" in README
    assert lo <= a["goles"] <= hi
