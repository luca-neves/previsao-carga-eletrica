"""API de leitura das previsões emitidas.

    uvicorn carga.api:app
"""
import json
from datetime import date
from typing import Literal

from fastapi import FastAPI, HTTPException

from carga import AREAS, REGISTRO

app = FastAPI(title="Previsão de carga elétrica", version="1.0.0",
              description="Carga horária do dia seguinte nos quatro subsistemas do Brasil, em MW médios.")


def abrir(caminho):
    if not caminho.exists():
        raise HTTPException(404, f"{caminho.stem}: não há registro. Veja /previsoes.")
    return json.loads(caminho.read_text(encoding="utf-8"))


@app.get("/previsoes")
def dias_com_previsao() -> list[str]:
    return sorted((f.stem for f in (REGISTRO / "previsoes").glob("*.json")), reverse=True)


@app.get("/previsoes/{dia}")
def previsao(dia: date | Literal["ultima"], area: Literal["SECO", "S", "NE", "N"] | None = None):
    if dia == "ultima":
        dias = dias_com_previsao()
        if not dias:
            raise HTTPException(404, "Nenhuma previsão emitida ainda.")
        dia = dias[0]
    d = abrir(REGISTRO / "previsoes" / f"{dia}.json")
    if area:
        d["areas"] = {area: d["areas"][area]}
    return d


@app.get("/modelo")
def modelo():
    return abrir(REGISTRO / "versoes.json")


@app.get("/saude")
def saude():
    """Alertas ativos e as medidas que os geram. Resposta 503 quando há alerta, para o monitor externo enxergar."""
    s = abrir(REGISTRO / "saude.json")
    if s["alertas"]:
        raise HTTPException(503, s)
    return s


@app.get("/areas")
def areas() -> dict[str, str]:
    return AREAS
