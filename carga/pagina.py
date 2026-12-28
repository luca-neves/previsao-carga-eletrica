"""Junta o registro num arquivo só para a página ler: site/dados.js.

    python -m carga.pagina
"""
import json
import sys

import pandas as pd

from carga import AREAS, RAIZ, REGISTRO
from carga.avaliar import MODELO
from carga.incerteza import faixas_no_passado
from carga.simular import PROVA


def inteiros(s):
    return [None if pd.isna(v) else round(float(v)) for v in s]


def main():
    ler = lambda nome: json.loads((REGISTRO / nome).read_text(encoding="utf-8"))
    p = pd.read_parquet(REGISTRO / "simulacao.parquet").rename(columns={MODELO: "previsto"})
    f = faixas_no_passado(p[["area", "dia", "hora_n", "carga", "programada", "previsto"]])
    f = f[f["dia"] >= PROVA].sort_values(["area", "dia", "hora_n"])
    dias = pd.date_range(PROVA, f["dia"].max())
    grade = pd.MultiIndex.from_product([dias, range(24)], names=["dia", "hora_n"])
    series = {}
    for area, g in f.groupby("area"):
        g = g.set_index(["dia", "hora_n"]).reindex(grade)
        series[area] = {"real": inteiros(g["carga"]), "ons": inteiros(g["programada"]), "previsto": inteiros(g["previsto"]), "folga": inteiros(g["alto"] - g["previsto"])}
    emitidas = sorted((REGISTRO / "previsoes").glob("*.json"))
    d = {"areas": AREAS, "inicio": PROVA, "dias": len(dias), "series": series, "avaliacao": ler("avaliacao.json"),
         "disputas": ler("simulacao.json")["trocas"], "politicas": {k: ler("simulacao.json")["prova_2026"]["Brasil"][k] for k in ("nunca", "todo mês", "com portão")}, "saude": ler("saude.json"),
         "amanha": json.loads(emitidas[-1].read_text(encoding="utf-8")) if emitidas else None}
    (RAIZ / "site" / "dados.js").write_text("const D = " + json.dumps(d, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"site/dados.js: {len(dias)} dias, previsão de {d['amanha']['dia'] if emitidas else 'nenhum dia'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
