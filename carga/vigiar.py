"""Confere as previsões emitidas contra o que aconteceu e diz se o modelo continua saudável."""
import pandas as pd

from carga.medida import erro

LIMITES = {"erro_7_dias": 1.5, "vies_14_dias": 0.02, "cobertura_28_dias": 0.80, "horas_faltando": 0}


def saude(p, horas, referencia):
    """`p`: previsões com carga conhecida (dia, area, carga, previsto, baixo, alto).
    `referencia`: erro médio da simulação. Devolve as medidas e a lista de alertas, vazia quando está tudo bem."""
    p = p.dropna(subset=["carga", "previsto"])
    ultimo = p["dia"].max()
    j = {n: p[p["dia"] > ultimo - pd.Timedelta(days=n)] for n in (7, 14, 28)}
    medidas = {
        "ultimo_dia_conferido": str(ultimo.date()),
        "erro_7_dias": erro(j[7]["carga"], j[7]["previsto"]), "erro_de_referencia": referencia,
        "vies_14_dias": float(j[14]["previsto"].sum() / j[14]["carga"].sum() - 1),
        "cobertura_28_dias": float(((j[28]["carga"] >= j[28]["baixo"]) & (j[28]["carga"] <= j[28]["alto"]))[j[28]["baixo"].notna()].mean()),
    }
    recentes = horas[(horas["hora"] >= ultimo - pd.Timedelta(days=6)) & (horas["hora"] < ultimo + pd.Timedelta(days=1))]
    medidas["horas_faltando"] = int(recentes[["verificada", "temperatura"]].isna().sum().sum())
    alertas = []
    if medidas["erro_7_dias"] > LIMITES["erro_7_dias"] * referencia:
        alertas.append(f"erro da semana em {medidas['erro_7_dias']:.1%}, contra {referencia:.1%} de referência")
    if abs(medidas["vies_14_dias"]) > LIMITES["vies_14_dias"]:
        alertas.append(f"previsão {medidas['vies_14_dias']:+.1%} em relação ao real, na média de 14 dias")
    if medidas["cobertura_28_dias"] < LIMITES["cobertura_28_dias"]:
        alertas.append(f"a faixa de 90% só conteve {medidas['cobertura_28_dias']:.0%} das horas em 28 dias")
    if medidas["horas_faltando"] > LIMITES["horas_faltando"]:
        alertas.append(f"{medidas['horas_faltando']} valores faltando na última semana")
    return {"medidas": medidas, "alertas": alertas}
