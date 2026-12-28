"""A rotina de todo dia: coleta, confere o que foi previsto, decide se troca o modelo e emite a previsão de amanhã.

    python -m carga.diario                     # hoje
    python -m carga.diario --hoje 2026-12-20   # refaz um dia, só com o que se sabia nele (não coleta)

Sai com código 1 se não puder emitir. Previsão já emitida não é reescrita.
"""
import argparse
import json
import sys
from datetime import date, datetime, timezone

import pandas as pd

from carga import AREAS, HORAS, REGISTRO, conjunto
from carga.coletar import FalhaNaColeta, atualizar
from carga.incerteza import com_faixa
from carga.medida import erro
from carga.portao import disputar
from carga.variaveis import DEFASAGEM
from carga.vigiar import saude

DIAS_ENTRE_DISPUTAS = 28


def ler_json(caminho, padrao):
    return json.loads(caminho.read_text(encoding="utf-8")) if caminho.exists() else padrao


def gravar_json(caminho, dado):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps(dado, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def modelo_no_ar(base, hoje, registro):
    """O modelo atual, disputado a cada 28 dias. Grava a versão nova e o relato da disputa."""
    pasta, historico = registro / "modelo", registro / "versoes.json"
    versoes = ler_json(historico, [])
    atual = conjunto.abrir(pasta) if (pasta / "redes.npz").exists() else None
    if atual is not None and (pd.Timestamp(hoje) - pd.Timestamp(versoes[-1]["disputa"])).days < DIAS_ENTRE_DISPUTAS:
        return atual, versoes
    modelo, relato = disputar(atual, base, hoje)
    numero = versoes[-1]["versao"] + int(relato["trocou"]) if versoes else 1
    versoes.append({"disputa": str(hoje), "versao": numero, **relato})
    if relato["trocou"]:
        modelo.salvar(pasta)
    gravar_json(historico, versoes)
    return modelo, versoes


def previsoes_emitidas(registro):
    partes = []
    for arquivo in sorted((registro / "previsoes").glob("*.json")):
        d = json.loads(arquivo.read_text(encoding="utf-8"))
        for area, v in d["areas"].items():
            partes.append(pd.DataFrame(v).assign(area=area, dia=pd.Timestamp(d["dia"]), hora_n=range(24)))
    if not partes:
        return pd.DataFrame({"area": pd.Series(dtype=str), "dia": pd.Series(dtype="datetime64[us]"), "hora_n": pd.Series(dtype=int),
                             "previsto": [], "baixo": [], "alto": []})
    return pd.concat(partes, ignore_index=True)


def rodar(hoje, horas, registro=REGISTRO):
    hoje = pd.Timestamp(hoje)
    amanha = hoje + pd.Timedelta(days=1)
    horas = horas.copy()
    horas.loc[horas["hora"] >= hoje, "verificada"] = float("nan")   # nada do futuro entra, mesmo refazendo um dia antigo
    dados = conjunto.preparar(horas)
    t = dados.t
    alvo = t[t["dia"] == amanha]
    if len(alvo) < 24 * len(AREAS) or alvo["l2"].isna().any() or alvo["nivel"].isna().any():
        raise FalhaNaColeta(f"Faltam dados de {(amanha - pd.Timedelta(days=DEFASAGEM)).date()} para prever {amanha.date()}.")
    modelo, versoes = modelo_no_ar(dados, hoje, registro)

    # erros recentes do modelo que está no ar, para a faixa. São previsões refeitas em dias que ele pode ter visto no
    # treino, então só servem enquanto não há previsões emitidas de verdade em número suficiente
    real = t[["area", "dia", "hora_n", "carga", "programada"]]
    emitidas = previsoes_emitidas(registro).merge(real, on=["area", "dia", "hora_n"])
    conferidas = emitidas.dropna(subset=["carga"])
    simuladas = pd.read_parquet(registro / "simulacao.parquet")
    simuladas = simuladas[simuladas["dia"] < hoje].rename(columns={"com portão": "previsto"})
    base = pd.concat([simuladas[~simuladas["dia"].isin(conferidas["dia"])], conferidas])[["area", "dia", "hora_n", "carga", "previsto"]]

    destino = registro / "previsoes" / f"{amanha.date()}.json"
    if not destino.exists():
        p = com_faixa(modelo.prever(dados, amanha, amanha + pd.Timedelta(days=1)), base).sort_values(["area", "hora_n"])
        gravar_json(destino, {
            "dia": str(amanha.date()), "emitida_em": datetime.now(timezone.utc).isoformat(timespec="seconds"), "versao": versoes[-1]["versao"],
            "ultimo_dia_de_carga": str((hoje - pd.Timedelta(days=1)).date()),
            "areas": {a: {c: [round(float(v)) for v in g[c]] for c in ("previsto", "baixo", "alto")} for a, g in p.groupby("area")}})
    situacao = {"rodou_em": str(hoje.date()), "versao": versoes[-1]["versao"], "previsoes_conferidas": int(conferidas["dia"].nunique()), "alertas": [], "medidas": {}}
    if conferidas["dia"].nunique() >= 7:
        referencia = erro(simuladas["carga"], simuladas["previsto"])
        situacao |= saude(conferidas, horas, referencia)
    gravar_json(registro / "saude.json", situacao)
    return destino, situacao


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--hoje", type=date.fromisoformat, help="refaz a rotina de um dia passado, sem coletar")
    o = a.parse_args()
    try:
        horas = pd.read_parquet(HORAS) if o.hoje else atualizar()[0]
        destino, situacao = rodar(o.hoje or datetime.now().date(), horas)
    except FalhaNaColeta as erro_de_coleta:
        print(f"NÃO EMITIU: {erro_de_coleta}", file=sys.stderr)
        sys.exit(1)
    print(f"previsão em {destino}, versão {situacao['versao']}")
    for alerta in situacao["alertas"]:
        print("ALERTA:", alerta)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
