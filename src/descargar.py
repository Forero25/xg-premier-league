"""Descarga la Premier League 2015/16 del repositorio abierto de StatsBomb.

Los datos no se versionan ni se redistribuyen: el acuerdo de uso de StatsBomb
lo prohíbe. Cada quien los baja de la fuente con este script.
"""
import concurrent.futures as cf
import json
import pathlib
import urllib.request

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
COMPETICION, TEMPORADA = 2, 27  # Premier League, 2015/2016
RAW = pathlib.Path("data/raw")


def bajar(url: str, destino: pathlib.Path) -> None:
    if destino.exists() and destino.stat().st_size > 0:
        return
    destino.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r:
        destino.write_bytes(r.read())


def main(limite: int | None = None) -> None:
    partidos_json = RAW / "matches.json"
    bajar(f"{BASE}/matches/{COMPETICION}/{TEMPORADA}.json", partidos_json)
    partidos = sorted(json.loads(partidos_json.read_text()), key=lambda p: (p["match_date"], p["match_id"]))[:limite]
    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda p: bajar(f"{BASE}/events/{p['match_id']}.json", RAW / "events" / f"{p['match_id']}.json"), partidos))
    print(f"{len(partidos)} partidos en {RAW}")


if __name__ == "__main__":
    main()
