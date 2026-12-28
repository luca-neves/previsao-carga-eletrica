"""A árvore do conjunto (LightGBM). Aprende a razão entre a carga da hora e o nível da área na última semana."""
import lightgbm as lgb
import pandas as pd

from carga.variaveis import COLUNAS, utilizaveis

PARAMETROS = {"objective": "l1", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 60, "feature_fraction": 0.7,
              "bagging_fraction": 0.8, "bagging_freq": 1, "verbosity": -1, "seed": 7, "deterministic": True, "force_row_wise": True,
              "num_threads": 6}
ARVORES = 500


def treinar(t, ate):
    """Treina só com dias cuja carga já era conhecida em `ate` (o dia da emissão)."""
    d = utilizaveis(t)
    d = d[(d["dia"] < pd.Timestamp(ate)) & d["alvo"].notna()]
    return lgb.train(PARAMETROS, lgb.Dataset(d[COLUNAS], d["alvo"], categorical_feature=["area_n", "dia_semana"]), ARVORES)


def prever(modelo, t):
    d = utilizaveis(t).copy()
    d["previsto"] = modelo.predict(d[COLUNAS]) * d["nivel"]
    return d

