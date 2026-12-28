"""Busca carga e temperatura prevista e mantém dados/horas.parquet, uma linha por área e hora.

    python -m carga.coletar

Fontes: ONS (carga verificada e carga programada na véspera) e Open-Meteo (a previsão do tempo como ela era
dois dias antes de cada hora). A temperatura medida não entra: na hora de prever, ninguém a conhece.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import httpx
import pandas as pd
import truststore
from pydantic import AwareDatetime, BaseModel, Field, TypeAdapter

from carga import AREAS, CIDADES, HORAS

truststore.inject_into_ssl()     # usa os certificados do sistema: funciona atrás de antivírus e proxy

ONS = "https://apicarga.ons.org.br/prd/"
TEMPO = "https://previous-runs-api.open-meteo.com/v1/forecast"
COMECO = date(2024, 1, 18)      # a previsão do tempo arquivada começa em 20/01/2024
REFAZER = 10                    # dias recentes que o ONS ainda revisa
POR_PEDIDO = 30                 # acima de ~100 dias a API do ONS corta a resposta sem avisar


class Verificada(BaseModel):
    din_referenciautc: AwareDatetime
    val_cargaglobal: float = Field(gt=300, lt=90_000)   # MW médios


class Programada(BaseModel):
    din_referenciautc: AwareDatetime
    val_cargaglobalprogramada: float = Field(gt=300, lt=90_000)


class FalhaNaColeta(RuntimeError):
    pass


def pedir(cliente, url, **parametros):
    """GET com até 5 tentativas. Pedido recusado por excesso (429) espera a cota do minuto virar."""
    for tentativa in range(5):
        try:
            r = cliente.get(url, params=parametros)
            if r.status_code == 429:
                ultimo = f"429: {r.text[:120]}"
                time.sleep(61)
                continue
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, ValueError) as erro:
            ultimo = erro
            time.sleep(2 ** tentativa)
    raise FalhaNaColeta(f"{url} {parametros}: {ultimo!r}")


def carga_do_ons(cliente, area, de, ate, tipo):
    """Média horária em hora de Brasília. Linha fora do contrato é descartada e contada."""
    caminho, modelo, coluna = {"verificada": ("cargaverificada", Verificada, "val_cargaglobal"),
                               "programada": ("cargaprogramada", Programada, "val_cargaglobalprogramada")}[tipo]
    linhas, rejeitadas = [], 0
    for l in pedir(cliente, ONS + caminho, dat_inicio=str(de), dat_fim=str(ate), cod_areacarga=area):
        try:
            linhas.append(modelo.model_validate(l))
        except ValueError:
            rejeitadas += 1
    if rejeitadas:
        print(f"{area} {tipo} {de} a {ate}: {rejeitadas} linhas fora do contrato", file=sys.stderr)
    if not linhas:
        return pd.Series(dtype=float, name=tipo)
    # o ONS carimba o fim da meia hora, em UTC: 03:30Z é o intervalo de 00:00 a 00:30 em Brasília
    fim = pd.DatetimeIndex([l.din_referenciautc for l in linhas]).tz_convert("America/Sao_Paulo").tz_localize(None)
    s = pd.Series([getattr(l, coluna) for l in linhas], index=fim - timedelta(minutes=30), name=tipo)
    s = s[~s.index.duplicated(keep="last")]
    g = s.groupby(s.index.floor("h")).agg(["mean", "size"])
    return g.loc[g["size"] == 2, "mean"].rename(tipo)   # hora com meia hora faltando fica vazia


def temperatura_prevista(cliente, area, de, ate):
    """Previsão emitida pelo menos 48 h antes de cada hora, média das cidades ponderada pela população."""
    cidades = CIDADES[area]
    r = pedir(cliente, TEMPO, latitude=",".join(str(c[0]) for c in cidades), longitude=",".join(str(c[1]) for c in cidades),
              start_date=str(de), end_date=str(ate), hourly="temperature_2m_previous_day2", timezone="America/Sao_Paulo")
    if len(r) != len(cidades):
        raise FalhaNaColeta(f"Open-Meteo devolveu {len(r)} cidades de {len(cidades)} em {area}")
    t = pd.DataFrame({i: pd.Series(c["hourly"]["temperature_2m_previous_day2"], pd.to_datetime(c["hourly"]["time"]), dtype=float)
                      for i, c in enumerate(r)})
    peso = pd.Series([c[2] for c in cidades])
    return ((t * peso).sum(axis=1) / (t.notna() * peso).sum(axis=1)).where(t.notna().sum(axis=1) > len(cidades) / 2).rename("temperatura")


def em_blocos(nome, de, ate, dias, funcao, hoje):
    """Chama `funcao` bloco a bloco e guarda em disco os blocos já fechados, para retomar de onde parou."""
    partes, inicio = [], de
    while inicio <= ate:
        fim = min(inicio + timedelta(days=dias - 1), ate)
        guardado = HORAS.parent / "blocos" / f"{nome}_{inicio}_{fim}.parquet"
        if guardado.exists():
            partes.append(pd.read_parquet(guardado).iloc[:, 0])
        else:
            s = funcao(inicio, fim)
            partes.append(s)
            if fim < hoje - timedelta(days=REFAZER) and len(s):
                guardado.parent.mkdir(parents=True, exist_ok=True)
                s.to_frame().to_parquet(guardado)
        inicio = fim + timedelta(days=1)
    return pd.concat(partes)


def buscar(de, hoje):
    """Todas as áreas. O ONS vai em paralelo; o Open-Meteo, um pedido por vez, por causa da cota gratuita por minuto."""
    amanha = hoje + timedelta(days=1)
    with httpx.Client(timeout=90) as cliente:
        def do_ons(tarefa):
            area, tipo = tarefa
            return em_blocos(f"{area}_{tipo}", de, hoje - timedelta(days=1) if tipo == "verificada" else amanha, POR_PEDIDO,
                             lambda a, b: carga_do_ons(cliente, area, a, b, tipo), hoje)
        tarefas = [(a, t) for a in AREAS for t in ("verificada", "programada")]
        with ThreadPoolExecutor(4) as fila:
            series = dict(zip(tarefas, fila.map(do_ons, tarefas)))
        for area in AREAS:
            series[area, "temperatura"] = em_blocos(f"{area}_temperatura", de, amanha, 90,
                                                    lambda a, b: temperatura_prevista(cliente, area, a, b), hoje)
    partes = []
    for area in AREAS:
        t = pd.concat({c: series[area, c] for c in ("verificada", "programada", "temperatura")}, axis=1)
        t.index.name = "hora"
        partes.append(t.reset_index().assign(area=area)[["area", "hora", "verificada", "programada", "temperatura"]])
    return pd.concat(partes)


def conferir(t, hoje):
    """Dia passado com menos de 24 horas é buraco da fonte: aparece no relato em vez de sumir na média."""
    passado = t[(t["hora"] < pd.Timestamp(hoje)) & (t["hora"] >= pd.Timestamp("2024-02-01"))]
    dias = (pd.Timestamp(hoje) - pd.Timestamp("2024-02-01")).days
    r = {}
    for area, g in passado.groupby("area"):
        r[area] = {c: dias * 24 - int(g[c].notna().sum()) for c in ("verificada", "programada", "temperatura")}
    return r


def atualizar(hoje=None):
    hoje = hoje or datetime.now().date()
    antiga = pd.read_parquet(HORAS) if HORAS.exists() else None
    de = COMECO
    if antiga is not None:
        de = max(COMECO, (antiga.dropna(subset=["verificada"])["hora"].max().date() - timedelta(days=REFAZER)))
    nova = buscar(de, hoje)     # a carga de hoje fica fora: o dia ainda não fechou
    if antiga is not None:
        nova = pd.concat([antiga[antiga["hora"] < pd.Timestamp(de)], nova])
    nova = nova.sort_values(["area", "hora"]).drop_duplicates(["area", "hora"], keep="last").reset_index(drop=True)
    HORAS.parent.mkdir(exist_ok=True)
    nova.to_parquet(HORAS, index=False)
    return nova, conferir(nova, hoje)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    tabela, faltas = atualizar()
    print(f"{len(tabela)} linhas, de {tabela['hora'].min()} a {tabela['hora'].max()}")
    print("horas faltando:", faltas)
