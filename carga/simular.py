"""Refaz 2026 como se cada dia fosse hoje e compara três políticas de retreino com a previsão oficial do ONS.

    python -m carga.simular

Todo mês o modelo pode ser refeito. Cada dia é previsto pelo modelo que estava no ar, com o que se sabia na véspera.
Grava registro/simulacao.parquet e registro/simulacao.json.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from carga import AREAS, HORAS, REGISTRO, conjunto
from carga.medida import erro
from carga.portao import DIAS_DE_PROVA, disputar
from carga.variaveis import DEFASAGEM

ESTREIA = "2025-07-01"      # primeiro modelo no ar; até dezembro de 2025 é ensaio
PROVA = "2026-01-01"        # daqui em diante é a prova que vale


def treinar_corte(ate):
    """Um treino por processo; a base é remontada em cada um."""
    base = conjunto.preparar(pd.read_parquet(HORAS))
    return conjunto.treinar(base, ate)


def politica(nome, base, modelos, meses, fim):
    modelo, partes, trocas = None, [], []
    for i, mes in enumerate(meses):
        if modelo is None or nome == "todo mês":
            modelo, relato = modelos[mes], {"trocou": True, "motivo": "primeira versão" if i == 0 else "todo mês"}
        elif nome == "com portão":
            modelo, relato = disputar(modelo, base, mes, treinar=lambda _, ate: modelos[pd.Timestamp(ate)])
        else:
            relato = {"trocou": False, "motivo": "nunca retreina"}
        trocas.append({"mes": mes.strftime("%Y-%m"), **relato})
        partes.append(modelo.prever(base, mes, meses[i + 1] if i + 1 < len(meses) else fim + pd.Timedelta(days=1)))
    return pd.concat(partes), trocas


def ons_sem_o_desvio(horas):
    """A previsão do ONS corrigida pelo desvio médio dela nos 28 dias já conhecidos. Adversário mais duro que o oficial."""
    partes = []
    for area, g in horas.groupby("area"):
        d = g.dropna(subset=["verificada", "programada"]).groupby(g["hora"].dt.normalize())[["verificada", "programada"]].sum()
        d = d.reindex(pd.date_range(d.index.min(), d.index.max() + pd.Timedelta(days=2)))
        fator = (d["verificada"].rolling(28, min_periods=14).sum() / d["programada"].rolling(28, min_periods=14).sum()).shift(DEFASAGEM)
        partes.append(pd.DataFrame({"area": area, "dia": fator.index, "fator": fator.to_numpy()}))
    return pd.concat(partes)


def quadro_de_erros(p):
    """Erro de cada previsão, por área e no país (soma das quatro áreas na mesma hora)."""
    p = p.dropna(subset=["carga", "programada", "repetir"])
    colunas = [c for c in p.columns if c not in ("area", "dia", "hora_n", "carga")]
    pais = p.groupby(["dia", "hora_n"]).filter(lambda g: len(g) == len(AREAS)).groupby(["dia", "hora_n"])[["carga", *colunas]].sum()
    r = {area: {c: erro(g["carga"], g[c]) for c in colunas} for area, g in p.groupby("area")}
    return {"Brasil": {c: erro(pais["carga"], pais[c]) for c in colunas}} | r


def main():
    base = conjunto.preparar(pd.read_parquet(HORAS))
    fim = base.t.loc[base.t["carga"].notna(), "dia"].max()
    meses = pd.date_range(ESTREIA, fim, freq="MS")
    # os modelos de todas as datas de corte são treinados antes, em paralelo: não dependem de quem ganha a disputa
    cortes = sorted({*meses, *(m - pd.Timedelta(days=DIAS_DE_PROVA + 1) for m in meses[1:])})
    with ProcessPoolExecutor(5) as fila:
        modelos = dict(zip(cortes, fila.map(treinar_corte, cortes)))
    chave = ["area", "dia", "hora_n"]
    p, _ = politica("todo mês", base, modelos, meses, fim)
    p = p[[*chave, "carga", "programada", "l7", "nivel", "arvore", "rede", "previsto"]].rename(columns={"previsto": "todo mês"})
    p = p.assign(repetir=p["l7"] * p["nivel"]).drop(columns=["l7", "nivel"])
    for nome in ("nunca", "com portão"):
        q, trocas = politica(nome, base, modelos, meses, fim)
        p = p.merge(q[[*chave, "previsto"]].rename(columns={"previsto": nome}), on=chave)
    p = p.merge(ons_sem_o_desvio(pd.read_parquet(HORAS)), on=["area", "dia"], how="left")
    p["ons_ajustado"] = p["programada"] * p.pop("fator")
    REGISTRO.mkdir(exist_ok=True)
    p.to_parquet(REGISTRO / "simulacao.parquet", index=False)
    saida = {"ensaio_2025": quadro_de_erros(p[p["dia"] < PROVA]), "prova_2026": quadro_de_erros(p[p["dia"] >= PROVA]),
             "ate": str(p.loc[p["carga"].notna(), "dia"].max().date()), "trocas": trocas}
    (REGISTRO / "simulacao.json").write_text(json.dumps(saida, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for parte in ("ensaio_2025", "prova_2026"):
        print("\n" + parte)
        print((pd.DataFrame(saida[parte]).T * 100).round(2).to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
