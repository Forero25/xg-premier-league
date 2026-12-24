"""Descarga la Premier League 2015/16 del repositorio abierto de StatsBomb.

Los datos no se versionan ni se redistribuyen: el acuerdo de uso de StatsBomb
lo prohíbe. Cada quien los baja de la fuente con este script.

Cada archivo se revisa antes de guardarlo y se escribe en un temporal que luego
se renombra. Antes se escribía directo en data/raw y un archivo existente con
tamaño mayor que cero se daba por bueno: si una descarga se cortaba a la mitad,
el JSON truncado quedaba en disco, la siguiente corrida se lo saltaba y el error
solo aparecía después, al leer los eventos en src/tiros.py. Además, un corte de
red pasajero tumbaba la descarga entera sin reintentar.
"""
import concurrent.futures as cf
import json
import os
import pathlib
import sys
import time
import urllib.request

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
COMPETICION, TEMPORADA = 2, 27  # Premier League, 2015/2016
RAW = pathlib.Path("data/raw")
UA = {"User-Agent": "xg-premier-league portfolio project (github.com/Forero25/xg-premier-league)"}


def pedir(url: str, intentos: int = 4, espera: float = 5) -> bytes:
    """Bytes de la URL; reintenta con espera creciente y se detiene con un mensaje si nunca responde."""
    for i in range(intentos):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            print("reintento", url, e, file=sys.stderr)
            if i < intentos - 1:
                time.sleep(espera * (i + 1))
    raise SystemExit(f"No se pudo leer {url}")


def validar(nombre: str, contenido: bytes) -> list:
    """La lista JSON si el archivo tiene la forma esperada; si no, detiene la descarga con el motivo.

    Los dos tipos de archivo de StatsBomb que se usan son listas: matches.json (partidos con
    match_id y match_date) y events/<id>.json (eventos con type). Una lista vacía también se rechaza.
    """
    try:
        datos = json.loads(contenido)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise SystemExit(f"{nombre}: no es JSON válido ({e})")
    if not isinstance(datos, list) or not datos:
        raise SystemExit(f"{nombre}: se esperaba una lista no vacía")
    claves = ("match_id", "match_date") if pathlib.Path(nombre).name == "matches.json" else ("type",)
    for n, d in enumerate(datos):
        faltan = [c for c in claves if not isinstance(d, dict) or c not in d]
        if faltan:
            raise SystemExit(f"{nombre}, elemento {n}: faltan las claves {faltan}")
    return datos


def valido(destino: pathlib.Path) -> bool:
    """True si el archivo ya está en disco y pasa la validación (así se reaprovechan descargas previas)."""
    if not destino.exists():
        return False
    try:
        validar(str(destino), destino.read_bytes())
        return True
    except SystemExit:
        return False


def bajar(url: str, destino: pathlib.Path, pedir=pedir) -> None:
    if valido(destino):
        return
    contenido = pedir(url)
    validar(str(destino), contenido)
    destino.parent.mkdir(parents=True, exist_ok=True)
    # se escribe en un temporal y se renombra: si algo falla, no queda un archivo a medias en data/raw
    tmp = destino.with_name(destino.name + ".tmp")
    tmp.write_bytes(contenido)
    os.replace(tmp, destino)


def main(limite: int | None = None, raw: pathlib.Path = RAW, pedir=pedir) -> int:
    partidos_json = raw / "matches.json"
    bajar(f"{BASE}/matches/{COMPETICION}/{TEMPORADA}.json", partidos_json, pedir)
    partidos = sorted(json.loads(partidos_json.read_bytes()), key=lambda p: (p["match_date"], p["match_id"]))[:limite]
    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda p: bajar(f"{BASE}/events/{p['match_id']}.json",
                                    raw / "events" / f"{p['match_id']}.json", pedir), partidos))
    print(f"{len(partidos)} partidos en {raw}")
    return len(partidos)


if __name__ == "__main__":
    main()
