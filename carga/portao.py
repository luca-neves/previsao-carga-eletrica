"""Decide se um modelo novo entra no lugar do atual.

O desafiante é treinado sem ver as últimas semanas. Os dois preveem essas semanas, e o novo só entra se errar
menos em pelo menos 90% das reamostragens de dias. Empate mantém o atual: troca sem ganho provado é só risco.
"""
import numpy as np
import pandas as pd

from carga import conjunto

DIAS_DE_PROVA = 28
CERTEZA = 0.90


def erro_por_dia(p):
    """Erro absoluto e carga de cada dia, somando áreas e horas. O dia é a unidade: as horas dele erram juntas."""
    v = p.dropna(subset=["carga", "previsto"])
    return pd.DataFrame({"erro": (v["carga"] - v["previsto"]).abs(), "carga": v["carga"]}).groupby(v["dia"]).sum()


def chance_de_ser_melhor(atual, novo, vezes=4000, semente=0):
    """Fração das reamostragens de dias em que o novo erra menos que o atual."""
    a, b = erro_por_dia(atual), erro_por_dia(novo)
    dias = a.index.intersection(b.index)
    if len(dias) < 14:
        raise ValueError(f"Só {len(dias)} dias em comum para comparar os modelos; são precisos 14.")
    dif = (b.loc[dias, "erro"] - a.loc[dias, "erro"]).to_numpy()
    sorteio = np.random.default_rng(semente).integers(0, len(dias), (vezes, len(dias)))
    return float((dif[sorteio].sum(axis=1) < 0).mean())


def disputar(atual, base, hoje, treinar=conjunto.treinar):
    """Devolve (modelo que fica, relato). `atual` None = primeira versão, entra sem disputa."""
    hoje = pd.Timestamp(hoje)
    if atual is None:
        return treinar(base, hoje), {"trocou": True, "motivo": "primeira versão"}
    inicio = hoje - pd.Timedelta(days=DIAS_DE_PROVA)
    # o dia-alvo mais antigo da prova foi emitido na véspera: o desafiante para de aprender antes disso
    desafiante = treinar(base, inicio - pd.Timedelta(days=1))
    pa, pn = atual.prever(base, inicio, hoje), desafiante.prever(base, inicio, hoje)
    ea, en = erro_por_dia(pa).sum(), erro_por_dia(pn).sum()
    chance = chance_de_ser_melhor(pa, pn)
    relato = {"erro_atual": float(ea["erro"] / ea["carga"]), "erro_novo": float(en["erro"] / en["carga"]),
              "chance_de_ser_melhor": chance, "trocou": chance >= CERTEZA}
    relato["motivo"] = f"o novo erra menos em {chance:.0%} das reamostragens"
    # aprovado, o modelo é refeito com todos os dias conhecidos, inclusive os da prova
    return (treinar(base, hoje) if relato["trocou"] else atual), relato
