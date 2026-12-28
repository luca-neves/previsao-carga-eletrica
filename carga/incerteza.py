"""Faixa de 90% tirada dos próprios erros recentes do modelo, por área e hora (conforme dividido, em janela móvel)."""
import numpy as np
import pandas as pd

JANELA = 56         # dias de erro usados
COBERTURA = 0.90


def largura(erros):
    """`erros`: colunas area, dia, hora_n, carga, previsto, de dias já conhecidos. Devolve o erro relativo tolerado por área e hora."""
    e = erros.dropna(subset=["carga", "previsto"])
    e = e[e["dia"] > e["dia"].max() - pd.Timedelta(days=JANELA)]
    if e["dia"].nunique() < 21:
        raise ValueError(f"Só {e['dia'].nunique()} dias de erro conhecidos; são precisos 21 para dar uma faixa.")
    r = ((e["carga"] - e["previsto"]).abs() / e["previsto"]).rename("r")
    # cada hora usa também os erros das vizinhas: 56 dias × 3 horas dão um corte menos nervoso
    vizinhas = pd.concat([pd.DataFrame({"area": e["area"], "hora_n": (e["hora_n"] + k) % 24, "r": r}) for k in (-1, 0, 1)])
    return vizinhas.groupby(["area", "hora_n"])["r"].quantile(COBERTURA, interpolation="higher").rename("largura")


def com_faixa(previsao, erros):
    p = previsao.merge(largura(erros).reset_index(), on=["area", "hora_n"], how="left")
    return p.assign(baixo=p["previsto"] * (1 - p["largura"]), alto=p["previsto"] * (1 + p["largura"])).drop(columns="largura")


def faixas_no_passado(p):
    """Refaz a faixa de cada dia com os erros conhecidos na véspera (até d-2). Serve para medir a cobertura de verdade."""
    dias = np.sort(p["dia"].unique())
    partes = []
    for d in dias:
        conhecidos = p[(p["dia"] <= d - np.timedelta64(2, "D")) & (p["dia"] > d - np.timedelta64(JANELA + 3, "D"))]
        if conhecidos["dia"].nunique() >= 21:
            partes.append(com_faixa(p[p["dia"] == d], conhecidos))
    return pd.concat(partes, ignore_index=True)
