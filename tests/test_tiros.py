import math

from src import tiros


def test_geometria_frente_al_arco():
    assert tiros.distancia(108, 40) == 12
    # Desde el punto penal (12 yardas) el arco de 8 yardas abarca 2*atan(4/12).
    assert math.isclose(tiros.angulo(108, 40), 2 * math.atan(4 / 12))
    assert tiros.angulo(108, 40) > tiros.angulo(108, 60) > tiros.angulo(119, 79)


def test_cono_entre_el_remate_y_los_postes():
    assert tiros.en_cono(114, 40, 108, 40)          # justo delante del arco
    assert not tiros.en_cono(114, 50, 108, 40)      # a un costado
    assert not tiros.en_cono(100, 40, 108, 40)      # detrás del rematador


def test_variables_no_usan_nada_posterior_al_remate():
    ev = {"location": [108, 40], "play_pattern": {"name": "Regular Play"}, "under_pressure": True,
          "shot": {"statsbomb_xg": 0.3, "end_location": [120, 40], "outcome": {"name": "Goal"}, "deflected": True,
                   "body_part": {"name": "Head"}, "technique": {"name": "Normal"}, "type": {"name": "Open Play"},
                   "freeze_frame": [
                       {"location": [118, 40], "teammate": False, "position": {"name": "Goalkeeper"}},
                       {"location": [112, 40], "teammate": False, "position": {"name": "Center Back"}},
                       {"location": [112, 70], "teammate": False, "position": {"name": "Left Back"}},
                       {"location": [110, 40], "teammate": True, "position": {"name": "Striker"}}]}}
    v = tiros.variables(ev)
    assert v["cabeza"] and v["bajo_presion"] and v["defensores_en_cono"] == 1 and v["arquero_en_cono"]
    assert v["arquero_dist_arco"] == 2 and v["rival_mas_cercano"] == 4
    assert not {"end_location", "outcome", "deflected", "gol", "xg_statsbomb"} & set(v)


def _remate(periodo, equipo, jugador, resultado="Saved", tipo="Open Play", cuadro=True):
    s = {"statsbomb_xg": 0.1, "outcome": {"name": resultado}, "body_part": {"name": "Right Foot"},
         "technique": {"name": "Normal"}, "type": {"name": tipo}}
    if cuadro:
        s["freeze_frame"] = [{"location": [118, 40], "teammate": False, "position": {"name": "Goalkeeper"}}]
    return {"type": {"name": "Shot"}, "period": periodo, "team": {"name": equipo}, "player": {"name": jugador},
            "location": [108, 40], "play_pattern": {"name": "Regular Play"}, "shot": s}


def _escribir_partidos(raiz):
    import json
    (raiz / "events").mkdir(parents=True)
    partidos = [  # a propósito fuera de orden: tabla() debe ordenarlos por fecha
        {"match_id": 20, "match_date": "2016-05-15", "match_week": 38,
         "home_team": {"home_team_name": "Arsenal"}, "away_team": {"away_team_name": "Aston Villa"}},
        {"match_id": 10, "match_date": "2015-08-08", "match_week": 1,
         "home_team": {"home_team_name": "Chelsea"}, "away_team": {"away_team_name": "Swansea City"}},
    ]
    (raiz / "matches.json").write_text(json.dumps(partidos))
    eventos = {
        10: [{"type": {"name": "Pass"}, "period": 1, "team": {"name": "Chelsea"}},
             _remate(1, "Chelsea", "A", resultado="Goal"),
             _remate(2, "Swansea City", "B", tipo="Penalty", cuadro=False)],
        20: [_remate(1, "Aston Villa", "C"),
             _remate(4, "Arsenal", "D"),                         # prórroga: sí entra
             _remate(5, "Arsenal", "E", resultado="Goal", tipo="Penalty", cuadro=False)],  # tanda: no entra
    }
    for i, evs in eventos.items():
        (raiz / "events" / f"{i}.json").write_text(json.dumps(evs))


def test_tabla_ordena_por_fecha_asigna_rival_y_deja_fuera_las_tandas(tmp_path, monkeypatch):
    _escribir_partidos(tmp_path)
    monkeypatch.setattr(tiros, "RAW", tmp_path)
    t = tiros.tabla()
    assert t.partido.tolist() == [10, 10, 20, 20]
    assert t.jugador.tolist() == ["A", "B", "C", "D"]
    assert t.rival.tolist() == ["Swansea City", "Chelsea", "Arsenal", "Aston Villa"]
    assert t.gol.tolist() == [True, False, False, False]
    assert t.penal.tolist() == [False, True, False, False]
    assert t.jornada.tolist() == [1, 1, 38, 38]


def test_tabla_sin_cuadro_no_inventa_defensores_ni_arquero(tmp_path, monkeypatch):
    _escribir_partidos(tmp_path)
    monkeypatch.setattr(tiros, "RAW", tmp_path)
    penal = tiros.tabla().set_index("jugador").loc["B"]
    assert not penal.con_cuadro and penal.defensores_en_cono == 0 and not penal.arquero_en_cono
    assert math.isnan(penal.rival_mas_cercano) and math.isnan(penal.arquero_dist_arco)


def test_tabla_con_limite_toma_los_primeros_partidos_por_fecha(tmp_path, monkeypatch):
    _escribir_partidos(tmp_path)
    monkeypatch.setattr(tiros, "RAW", tmp_path)
    assert set(tiros.tabla(limite=1).partido) == {10}
