"""Monta as variáveis de cada hora do dia-alvo só com o que se sabe na manhã da véspera.

Dia-alvo = d. A previsão sai na manhã de d-1, então o último dia completo de carga é d-2.
A temperatura é sempre a prevista 48 h antes, tanto no treino quanto na previsão de verdade.
"""
import holidays
import numpy as np
import pandas as pd

from carga import AREAS

DEFASAGEM = 2       # último dia de carga conhecido, contado a partir do dia-alvo
COLUNAS = ["area_n", "hora_n", "dia_semana", "dia_do_ano", "feriado", "vespera", "depois", "recesso", "ref_atipica",
           "l2", "l7", "l14", "media7", "mesmo_dia4", "nivel2", "tendencia",
           "temp", "temp_max", "temp_min", "temp_media", "temp_vespera", "temp_dif7", "temp_dif_semana"]


def calendario(dias):
    """Feriado nacional, carnaval e Corpus Christi, com véspera e dia seguinte."""
    anos = range(dias.min().year - 1, dias.max().year + 2)
    nacionais = set(pd.to_datetime(list(holidays.Brazil(years=anos, categories=("public", "optional")))))
    # ponto facultativo que não para o país: fora
    fracos = {d for d in nacionais if (d.month, d.day) in ((10, 28), (12, 24), (12, 31))}
    fora = nacionais - fracos
    e = pd.Series([d in fora for d in dias], index=dias)
    recesso = pd.Series([(d.month == 12 and d.day >= 22) or (d.month == 1 and d.day <= 4) for d in dias], index=dias)
    um = pd.Timedelta(days=1)
    return pd.DataFrame({"feriado": e, "vespera": [d + um in fora for d in dias], "depois": [d - um in fora for d in dias],
                         "recesso": recesso, "ref_atipica": [d - 7 * um in fora for d in dias]}, index=dias).astype(int)


def quadro(horas, coluna):
    """Dia × hora de uma coluna, com todos os dias do período, mesmo os que vieram sem dado."""
    q = horas.assign(dia=horas["hora"].dt.normalize(), h=horas["hora"].dt.hour).pivot(index="dia", columns="h", values=coluna)
    return q.reindex(pd.date_range(q.index.min(), q.index.max(), name="dia"), columns=range(24))


def montar(horas):
    """Uma linha por área, dia-alvo e hora. `carga` fica vazia nos dias que ainda não aconteceram."""
    partes = []
    for n, area in enumerate(AREAS):
        g = horas[horas["area"] == area]
        y, t = quadro(g, "verificada"), quadro(g, "temperatura")
        nivel = y.mean(axis=1, skipna=False).rolling(7, min_periods=5).mean().shift(DEFASAGEM)  # escala da área naquela semana
        fixas = calendario(y.index)
        colunas = {
            "l2": y.shift(2), "l7": y.shift(7), "l14": y.shift(14), "media7": y.rolling(7, min_periods=5).mean().shift(DEFASAGEM),
            "mesmo_dia4": pd.concat([y.shift(7 * k) for k in (1, 2, 3, 4)]).groupby(level=0).mean(),
        }
        relativas = {c: v.div(nivel, axis=0) for c, v in colunas.items()}
        media_dia = y.mean(axis=1, skipna=False)
        diarias = pd.DataFrame({
            "nivel2": media_dia.shift(2) / nivel, "tendencia": nivel / nivel.shift(7),
            "temp_max": t.max(axis=1), "temp_min": t.min(axis=1), "temp_media": t.mean(axis=1),
            "temp_vespera": t.mean(axis=1).shift(1), "temp_dif_semana": t.mean(axis=1) - t.mean(axis=1).rolling(7, min_periods=5).mean().shift(DEFASAGEM),
        }).join(fixas)
        horarias = relativas | {"temp": t, "temp_dif7": t - t.shift(7), "carga": y, "programada": quadro(g, "programada").reindex(y.index)}
        longa = pd.concat({c: v.stack(future_stack=True) for c, v in horarias.items()}, axis=1).reset_index(names=["dia", "hora_n"])
        longa = longa.merge(diarias.assign(nivel=nivel).reset_index(names="dia"), on="dia")
        partes.append(longa.assign(area=area, area_n=n))
    t = pd.concat(partes, ignore_index=True)
    t["dia_semana"], t["dia_do_ano"] = t["dia"].dt.day_of_week, t["dia"].dt.day_of_year
    t["alvo"] = t["carga"] / t["nivel"]
    return t


def utilizaveis(t):
    """Linhas com o mínimo para prever. Sem nível não há escala; sem temperatura o modelo segue pela carga."""
    return t[t["nivel"].notna() & t["l7"].notna() & np.isfinite(t["nivel"])]
