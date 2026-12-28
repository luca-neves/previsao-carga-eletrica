"""Mede a simulação de 2026: diferença para o ONS com intervalo, cobertura da faixa, erro por mês e por tipo de dia.

    python -m carga.avaliar      # grava registro/avaliacao.json
"""
import json
import sys

import numpy as np
import pandas as pd

from carga import AREAS, REGISTRO
from carga.incerteza import faixas_no_passado
from carga.medida import erro
from carga.simular import PROVA
from carga.variaveis import calendario

MODELO = "com portão"


def pais(p, colunas):
    g = p.dropna(subset=colunas).groupby(["dia", "hora_n"])
    return g[colunas].sum()[g.size() == len(AREAS)].reset_index()


def diferenca(b, rival, vezes=5000, modelo=MODELO):
    """Erro do modelo menos o do rival, em pontos percentuais, com intervalo de 95% por reamostragem de semanas inteiras."""
    semana = b["dia"].dt.to_period("W")
    s = pd.DataFrame({"m": (b["carga"] - b[modelo]).abs(), "r": (b["carga"] - b[rival]).abs(), "c": b["carga"]}).groupby(semana).sum().to_numpy()
    n = np.random.default_rng(0).integers(0, len(s), (vezes, len(s)))
    t = s[n].sum(axis=1)
    d = (t[:, 0] - t[:, 1]) / t[:, 2] * 100
    total = s.sum(axis=0)
    return {"diferenca": (total[0] - total[1]) / total[2] * 100, "de": float(np.quantile(d, 0.025)), "ate": float(np.quantile(d, 0.975)), "semanas": len(s)}


def main():
    p = pd.read_parquet(REGISTRO / "simulacao.parquet")
    colunas = ["carga", "programada", "ons_ajustado", "arvore", "rede", MODELO]
    v = p[p["dia"] >= PROVA]
    b = pais(v, [*colunas, "todo mês"])
    faixa = faixas_no_passado(p[["area", "dia", "hora_n", "carga", MODELO]].rename(columns={MODELO: "previsto"}))
    faixa = faixa[faixa["dia"] >= PROVA].dropna(subset=["carga"])
    dentro = (faixa["carga"] >= faixa["baixo"]) & (faixa["carga"] <= faixa["alto"])
    dias = pd.DatetimeIndex(sorted(b["dia"].unique()))
    c = calendario(dias)
    tipo = pd.Series(np.select([c["feriado"] == 1, (c["vespera"] + c["depois"] + c["recesso"]) > 0, dias.day_of_week >= 5],
                               ["feriado", "vizinho de feriado ou recesso", "fim de semana"], "dia comum"), index=dias)
    r = {
        "ate": str(p.loc[p["carga"].notna(), "dia"].max().date()), "horas": len(b),
        "erro": {n: erro(b["carga"], b[c_]) for n, c_ in (("modelo", MODELO), ("ons", "programada"), ("ons_ajustado", "ons_ajustado"), ("arvore", "arvore"), ("rede", "rede"))},
        "contra_ons": diferenca(b, "programada"), "contra_ons_ajustado": diferenca(b, "ons_ajustado"),
        "conjunto_contra_arvore": diferenca(b, "arvore", modelo="todo mês"),
        "vies": {n: float(b[c_].sum() / b["carga"].sum() - 1) for n, c_ in (("modelo", MODELO), ("ons", "programada"))},
        "cobertura": {"Brasil": float(dentro.mean())} | dentro.groupby(faixa["area"]).mean().to_dict(),
        "por_mes": {str(m): {"modelo": erro(g["carga"], g[MODELO]), "ons": erro(g["carga"], g["programada"]), "cobertura": float(dentro[faixa["dia"].dt.to_period("M") == m].mean())}
                    for m, g in b.groupby(b["dia"].dt.to_period("M"))},
        "por_tipo_de_dia": {t: {"dias": int(g["dia"].nunique()), "modelo": erro(g["carga"], g[MODELO]), "ons": erro(g["carga"], g["programada"])}
                            for t, g in b.groupby(b["dia"].map(tipo))},
    }
    (REGISTRO / "avaliacao.json").write_text(json.dumps(r, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
