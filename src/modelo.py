"""Entrena y evalúa el modelo de goles esperados. Escribe los resultados en publicado/.

Diseño fijado antes de mirar el conjunto de prueba:
- Solo tiros que no son penales.
- Entrenamiento: jornadas 1 a 28. Prueba: jornadas 29 a 38.
- Hiperparámetros fijos, sin búsqueda: el conjunto de prueba se usa una sola vez.
- Referencia: el xG que publica StatsBomb para los mismos tiros.
"""
import json
import pathlib
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import analisis

SEMILLA = 2016
CORTE = 28
NUM = ["distancia", "angulo", "defensores_en_cono", "rival_mas_cercano", "arquero_dist_arco"]
BOOL = ["cabeza", "de_primera", "bajo_presion", "mano_a_mano", "tras_regate", "arquero_en_cono"]
CAT = ["pie_o_otro", "tecnica", "tipo", "jugada"]
SIMPLE = ["distancia", "angulo", "cabeza"]
SALIDA = pathlib.Path("publicado")


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    X = df[NUM + BOOL + CAT].copy()
    X[BOOL] = X[BOOL].astype(int)
    for c in CAT:
        X[c] = X[c].astype("category")
    return X


def logit():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def gbm():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
                                          min_samples_leaf=40, categorical_features="from_dtype", random_state=SEMILLA)


def metricas(y, p) -> dict:
    return {"log_loss": log_loss(y, p, labels=[0, 1]), "brier": brier_score_loss(y, p), "auc": roc_auc_score(y, p)}


def publicable(x, decimales: int = 6):
    """Redondea los números de un resultado antes de publicarlo. Sin esto, el último dígito de una media o un
    cuantil cambia entre máquinas y la CI, que exige que publicado/ se reproduzca exacto, falla con el mismo resultado."""
    if isinstance(x, dict):
        return {k: publicable(v, decimales) for k, v in x.items()}
    if isinstance(x, list):
        return [publicable(v, decimales) for v in x]
    return round(float(x), decimales) if isinstance(x, float) else x


def diferencia_bootstrap(y, pa, pb, grupos, reps: int = 2000) -> dict:
    """Diferencia de log loss (a menos b) con remuestreo por partido."""
    rng = np.random.default_rng(SEMILLA)
    ll = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
    d = pd.Series(ll(np.clip(pa, 1e-9, 1 - 1e-9)) - ll(np.clip(pb, 1e-9, 1 - 1e-9)))
    por_partido = d.groupby(np.asarray(grupos)).agg(["sum", "count"]).to_numpy()
    idx = rng.integers(0, len(por_partido), size=(reps, len(por_partido)))
    sims = por_partido[idx, 0].sum(axis=1) / por_partido[idx, 1].sum(axis=1)
    return {"diferencia": float(d.mean()), "ic95": [float(np.quantile(sims, 0.025)), float(np.quantile(sims, 0.975))]}


def calibracion(y, p, cubos: int = 8) -> list[dict]:
    t = pd.DataFrame({"y": y, "p": p})
    t["cubo"] = pd.qcut(t.p, cubos, duplicates="drop")
    g = t.groupby("cubo", observed=True).agg(predicho=("p", "mean"), observado=("y", "mean"), tiros=("y", "size"))
    return [{k: (round(float(v), 4) if k != "tiros" else int(v)) for k, v in fila.items()} for fila in g.to_dict("records")]


def main() -> None:
    todos = pd.read_parquet("data/derived/tiros.parquet")
    df = todos[~todos.penal].reset_index(drop=True)
    X, y = preparar(df), df.gol.astype(int).to_numpy()
    tr, te = (df.jornada <= CORTE).to_numpy(), (df.jornada > CORTE).to_numpy()

    m_logit = logit().fit(X.loc[tr, SIMPLE], y[tr])
    m_gbm = gbm().fit(X[tr], y[tr])
    pred = {
        "tasa_base": np.full(te.sum(), y[tr].mean()),
        "logistica": m_logit.predict_proba(X.loc[te, SIMPLE])[:, 1],
        "gradient_boosting": m_gbm.predict_proba(X[te])[:, 1],
        "statsbomb": df.xg_statsbomb.to_numpy()[te],
    }
    partidos_te = df.partido.to_numpy()[te]
    prueba = {k: {kk: round(float(vv), 4) for kk, vv in metricas(y[te], p).items()} for k, p in pred.items()}
    comparaciones = {
        "gradient_boosting_menos_logistica": diferencia_bootstrap(y[te], pred["gradient_boosting"], pred["logistica"], partidos_te),
        "gradient_boosting_menos_statsbomb": diferencia_bootstrap(y[te], pred["gradient_boosting"], pred["statsbomb"], partidos_te),
    }

    # Predicciones fuera de muestra para toda la temporada: cada partido lo predice un modelo que no lo vio.
    oof = np.zeros(len(df))
    for a, b in GroupKFold(n_splits=5).split(X, y, groups=df.partido):
        oof[b] = gbm().fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
    df["xg"] = oof

    favor = df.groupby("equipo").agg(goles=("gol", "sum"), xg=("xg", "sum"), tiros=("gol", "size"))
    contra = df.groupby("rival").agg(goles_contra=("gol", "sum"), xg_contra=("xg", "sum"))
    equipos = favor.join(contra).reset_index()
    equipos["dif"] = equipos.goles - equipos.xg
    equipos = equipos.sort_values("dif", ascending=False)
    arsenal = (df[df.equipo == "Arsenal"].groupby("jugador").agg(goles=("gol", "sum"), xg=("xg", "sum"), tiros=("gol", "size"))
               .reset_index().sort_values("xg", ascending=False).head(10))

    extra = {
        "importancia_por_grupos": analisis.importancia_por_grupos(m_gbm, X[te], y[te], SEMILLA),
        "curva_distancia": analisis.curva_distancia(df.distancia.to_numpy()[te], y[te],
                                                    {"gradient_boosting": pred["gradient_boosting"], "statsbomb": pred["statsbomb"]}),
        "suerte_o_definicion": analisis.suerte_o_definicion(df, SEMILLA),
    }

    red = lambda t: json.loads(t.round(2).to_json(orient="records", force_ascii=False))
    SALIDA.mkdir(exist_ok=True)
    escribir = lambda n, d: (SALIDA / n).write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    escribir("metricas.json", {"prueba": prueba, "comparaciones": publicable(comparaciones),
                               "fuera_de_muestra_temporada": {"gradient_boosting": {k: round(float(v), 4) for k, v in metricas(y, oof).items()},
                                                              "statsbomb": {k: round(float(v), 4) for k, v in metricas(y, df.xg_statsbomb).items()}}})
    escribir("calibracion.json", {"gradient_boosting": calibracion(y[te], pred["gradient_boosting"]), "statsbomb": calibracion(y[te], pred["statsbomb"])})
    escribir("equipos.json", red(equipos))
    escribir("analisis.json", extra)
    escribir("arsenal.json", red(arsenal))
    escribir("metadata.json", {
        "fuente": "StatsBomb Open Data, Premier League 2015/16", "semilla": SEMILLA, "corte_jornada": CORTE,
        "tiros_totales": int(len(todos)), "penales_excluidos": int(todos.penal.sum()), "tiros_modelo": int(len(df)),
        "goles_modelo": int(y.sum()), "tiros_entrenamiento": int(tr.sum()), "tiros_prueba": int(te.sum()), "goles_prueba": int(y[te].sum()),
        "partidos": int(df.partido.nunique()), "con_cuadro_congelado": round(float(df.con_cuadro.mean()), 4),
        "versiones": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    })
    print(json.dumps({"prueba": prueba, "comparaciones": comparaciones}, indent=1))
    print(json.dumps(extra, indent=1, ensure_ascii=False))
    print(equipos.round(1).to_string(index=False))
    print(arsenal.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
