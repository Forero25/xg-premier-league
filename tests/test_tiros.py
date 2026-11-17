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
