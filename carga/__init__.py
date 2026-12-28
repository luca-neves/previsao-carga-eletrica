"""Previsão da carga elétrica do dia seguinte nos quatro subsistemas do Brasil."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
HORAS = RAIZ / "dados" / "horas.parquet"        # carga verificada, carga programada pelo ONS e temperatura prevista
REGISTRO = RAIZ / "registro"                    # previsões emitidas e versões do modelo: só cresce

AREAS = {"SECO": "Sudeste e Centro-Oeste", "S": "Sul", "NE": "Nordeste", "N": "Norte"}
# cidades que puxam o consumo de cada área, com a população em milhões como peso
CIDADES = {
    "SECO": [(-23.55, -46.63, 11.5), (-22.91, -43.20, 6.2), (-19.92, -43.94, 2.3), (-15.79, -47.88, 2.8), (-16.68, -49.25, 1.4), (-15.60, -56.10, 0.65)],
    "S": [(-25.43, -49.27, 1.8), (-30.03, -51.23, 1.3), (-27.60, -48.55, 0.54), (-23.31, -51.16, 0.56)],
    "NE": [(-12.97, -38.50, 2.4), (-8.05, -34.88, 1.5), (-3.73, -38.52, 2.4), (-5.79, -35.21, 0.75)],
    "N": [(-1.46, -48.49, 1.3), (-3.12, -60.02, 2.1), (-2.53, -44.30, 1.0)],
}
