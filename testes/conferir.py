"""Refaz os números publicados por outro caminho: SQL direto na base coletada, sem passar pelo código que os gerou.

    python testes/conferir.py              # sai com 1 se algo não bater
    python testes/conferir.py --previsoes  # só as previsões emitidas; é o que a rotina diária usa
    python testes/conferir.py --sabotar    # altera um número de cada tipo e confere que a diferença aparece
"""
import copy
import json
import sys
from pathlib import Path

import duckdb

RAIZ = Path(__file__).resolve().parent.parent
R, HORAS = (RAIZ / "registro").as_posix(), (RAIZ / "dados" / "horas.parquet").as_posix()

ERRO = f"""
with t as (
  select s.dia, s.hora_n, sum(h.verificada) c, sum(h.programada) o, sum(s."com portão") m
  from '{R}/simulacao.parquet' s join '{HORAS}' h on h.area = s.area and h.hora = s.dia + to_hours(s.hora_n::int)
  where s.dia >= date '2026-01-01' and h.verificada is not null and h.programada is not null and s.ons_ajustado is not null
  group by all having count(*) = 4)
select {{}} from t"""


def conferir_previsoes(previsoes):
    con, falhas = duckdb.connect(), []
    for nome, d in previsoes.items():
        for area, v in d["areas"].items():
            if len(v["previsto"]) != 24 or not all(b < p < c for b, p, c in zip(v["baixo"], v["previsto"], v["alto"])):
                falhas.append(f"previsão {nome} {area}: faixa incoerente")
            # a previsão tem de caber perto do que a área já consumiu nos 60 dias anteriores
            menor, maior = con.sql(f"select min(verificada), max(verificada) from '{HORAS}' where area='{area}' and hora between date '{d['dia']}' - 61 and date '{d['dia']}'").fetchone()
            if min(v["previsto"]) < 0.8 * menor or max(v["previsto"]) > 1.2 * maior:
                falhas.append(f"previsão {nome} {area}: fora do que a área consome ({menor:.0f} a {maior:.0f})")
    return falhas


def conferir_avaliacao(a):
    """Só vale com a base que gerou a avaliação: o ONS revisa os últimos dias, e a base coletada hoje já não dá os mesmos números."""
    con, falhas = duckdb.connect(), []

    def bate(nome, publicado, refeito, tolerancia=1e-6):
        if abs(publicado - refeito) > tolerancia:
            falhas.append(f"{nome}: publicado {publicado}, refeito {refeito}")

    n, m, o, vm, vo = con.sql(ERRO.format("count(*), sum(abs(c-m))/sum(c), sum(abs(c-o))/sum(c), sum(m)/sum(c)-1, sum(o)/sum(c)-1")).fetchone()
    bate("horas", a["horas"], n)
    bate("erro do modelo", a["erro"]["modelo"], m)
    bate("erro do ONS", a["erro"]["ons"], o)
    bate("viés do modelo", a["vies"]["modelo"], vm)
    bate("viés do ONS", a["vies"]["ons"], vo)
    bate("diferença para o ONS", a["contra_ons"]["diferenca"], (m - o) * 100)
    meses = con.sql(ERRO.format("strftime(dia, '%Y-%m') mes, sum(abs(c-m))/sum(c), sum(abs(c-o))/sum(c)") + " group by mes").fetchall()
    if len(meses) != len(a["por_mes"]):
        falhas.append(f"meses: publicados {len(a['por_mes'])}, refeitos {len(meses)}")
    for mes, em, eo in meses:
        bate(f"modelo em {mes}", a["por_mes"][mes]["modelo"], em)
        bate(f"ONS em {mes}", a["por_mes"][mes]["ons"], eo)
    return falhas


def conferir(a, previsoes):
    return conferir_avaliacao(a) + conferir_previsoes(previsoes)


def main():
    a = json.loads((RAIZ / "registro" / "avaliacao.json").read_text(encoding="utf-8"))
    previsoes = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in (RAIZ / "registro" / "previsoes").glob("*.json")}
    if "--previsoes" in sys.argv:
        falhas = conferir_previsoes(previsoes)
        print("\n".join(falhas) or f"{len(previsoes)} previsões emitidas, todas coerentes")
        sys.exit(bool(falhas))
    if "--sabotar" not in sys.argv:
        falhas = conferir(a, previsoes)
        print("\n".join(falhas) or f"tudo bate: {a['horas']} horas, {len(a['por_mes'])} meses, {len(previsoes)} previsões emitidas")
        sys.exit(bool(falhas))
    erros = {"erro do modelo": lambda x, p: x["erro"].update(modelo=x["erro"]["modelo"] - 0.0005),
             "um mês do ONS": lambda x, p: x["por_mes"]["2026-05"].update(ons=0.03),
             "mês sumido": lambda x, p: x["por_mes"].pop("2026-03"),
             "previsão com unidade trocada": lambda x, p: next(iter(p.values()))["areas"]["S"].update({c: [v / 1000 for v in next(iter(p.values()))["areas"]["S"][c]] for c in ("baixo", "previsto", "alto")})}
    pegos = 0
    for nome, estraga in erros.items():
        x, p = copy.deepcopy(a), copy.deepcopy(previsoes)
        estraga(x, p)
        try:
            pegou = bool(conferir(x, p))
        except KeyError:
            pegou = True
        pegos += pegou
        print("PEGO  " if pegou else "PASSOU", nome)
    sys.exit(pegos != len(erros))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
