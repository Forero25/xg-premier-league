"""Pruebas sin red de la descarga: un servidor falso sustituye a StatsBomb."""
import json

import pytest

from src import descargar

PARTIDOS = [{"match_id": 2, "match_date": "2015-08-09"}, {"match_id": 1, "match_date": "2015-08-08"}]
EVENTOS = [{"type": {"name": "Starting XI"}}, {"type": {"name": "Shot"}}]


def servidor(respuestas):
    """Función con la firma de pedir() que devuelve respuestas fijas por URL y anota las llamadas."""
    llamadas = []

    def pedir(url):
        llamadas.append(url)
        r = respuestas[url]
        return r.pop(0) if isinstance(r, list) else r

    pedir.llamadas = llamadas
    return pedir


def url_partidos():
    return f"{descargar.BASE}/matches/{descargar.COMPETICION}/{descargar.TEMPORADA}.json"


def url_eventos(i):
    return f"{descargar.BASE}/events/{i}.json"


def test_validar_acepta_la_forma_de_statsbomb():
    assert len(descargar.validar("data/raw/matches.json", json.dumps(PARTIDOS).encode())) == 2
    assert len(descargar.validar("data/raw/events/1.json", json.dumps(EVENTOS).encode())) == 2


@pytest.mark.parametrize("contenido", [
    b"",                                   # respuesta vacía
    b'[{"match_id": 1, "match_date": "2015',  # descarga cortada a la mitad
    b"<html>404: Not Found</html>",        # página de error
    b"[]",                                 # lista vacía
    b'{"match_id": 1}',                    # objeto y no lista
    b'[{"match_id": 1}]',                  # falta match_date
])
def test_validar_rechaza_partidos_malos(contenido):
    with pytest.raises(SystemExit):
        descargar.validar("data/raw/matches.json", contenido)


def test_validar_rechaza_eventos_sin_tipo():
    with pytest.raises(SystemExit, match="type"):
        descargar.validar("data/raw/events/1.json", b'[{"id": "a"}]')


def test_descarga_completa_en_orden_de_fecha(tmp_path):
    pedir = servidor({url_partidos(): json.dumps(PARTIDOS).encode(),
                      url_eventos(1): json.dumps(EVENTOS).encode(),
                      url_eventos(2): json.dumps(EVENTOS).encode()})
    assert descargar.main(limite=1, raw=tmp_path, pedir=pedir) == 1
    # con límite 1 se baja el partido más antiguo (match_id 1), no el primero de la lista
    assert (tmp_path / "events" / "1.json").exists() and not (tmp_path / "events" / "2.json").exists()
    assert not list(tmp_path.rglob("*.tmp"))


def test_archivo_truncado_en_disco_se_vuelve_a_bajar(tmp_path):
    (tmp_path / "events").mkdir()
    truncado = tmp_path / "events" / "1.json"
    truncado.write_bytes(b'[{"type": {"name": "Sh')  # lo que dejaba un corte con la versión anterior
    pedir = servidor({url_eventos(1): json.dumps(EVENTOS).encode()})
    descargar.bajar(url_eventos(1), truncado, pedir)
    assert pedir.llamadas == [url_eventos(1)]
    assert json.loads(truncado.read_bytes()) == EVENTOS


def test_archivo_valido_en_disco_no_se_vuelve_a_bajar(tmp_path):
    destino = tmp_path / "events" / "1.json"
    destino.parent.mkdir()
    destino.write_text(json.dumps(EVENTOS), encoding="utf-8")
    pedir = servidor({})
    descargar.bajar(url_eventos(1), destino, pedir)
    assert pedir.llamadas == []


def test_respuesta_mala_no_deja_archivo(tmp_path):
    destino = tmp_path / "events" / "1.json"
    pedir = servidor({url_eventos(1): b"<html>rate limited</html>"})
    with pytest.raises(SystemExit):
        descargar.bajar(url_eventos(1), destino, pedir)
    assert not destino.exists() and not list(tmp_path.rglob("*.tmp"))


def test_pedir_reintenta_y_luego_se_detiene(monkeypatch):
    intentos = []

    class Respuesta:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"[]"

    def urlopen(req, timeout):
        intentos.append(req.get_header("User-agent"))
        if len(intentos) < 3:
            raise OSError("corte de red")
        return Respuesta()

    monkeypatch.setattr(descargar.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(descargar.time, "sleep", lambda s: None)
    assert descargar.pedir("https://ejemplo", intentos=4) == b"[]"
    assert len(intentos) == 3 and "xg-premier-league" in intentos[0]

    intentos.clear()
    monkeypatch.setattr(descargar.urllib.request, "urlopen", lambda req, timeout: (_ for _ in ()).throw(OSError("caído")))
    with pytest.raises(SystemExit, match="No se pudo leer"):
        descargar.pedir("https://ejemplo", intentos=2)
