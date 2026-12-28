"""A rede neural do conjunto. Cada exemplo é um dia inteiro de uma área: entram os 14 últimos dias conhecidos,
a temperatura prevista e o calendário; saem as 24 horas de uma vez. O alvo é o mesmo da árvore: carga ÷ nível.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

from carga import AREAS
from carga.variaveis import DEFASAGEM, calendario, quadro

PASSADO = 14
SEMENTES = 5        # redes iguais com sorteios diferentes; a previsão é a média
EPOCAS, LOTE = 60, 128
torch.set_num_threads(4)


def montar_exemplos(horas, t):
    """`t` é a tabela de carga.variaveis.montar, de onde sai o nível. Dia com buraco no passado fica sem exemplo."""
    partes = []
    for n, area in enumerate(AREAS):
        g = horas[horas["area"] == area]
        y, temp = quadro(g, "verificada"), quadro(g, "temperatura")
        nivel = t[t["area"] == area].drop_duplicates("dia").set_index("dia")["nivel"]
        ano = 2 * np.pi * y.index.dayofyear.to_numpy() / 365.25
        fixas = np.column_stack([np.eye(4)[np.full(len(y), n)], np.eye(7)[y.index.day_of_week], calendario(y.index).to_numpy(), np.sin(ano), np.cos(ano)])
        for i in range(PASSADO + DEFASAGEM, len(y)):
            passado = y.iloc[i - DEFASAGEM - PASSADO + 1:i - DEFASAGEM + 1].to_numpy()
            tempo = temp.iloc[[i - 7, i - 2, i - 1, i]].to_numpy()
            nv = nivel.iloc[i]
            if np.isfinite(passado).all() and np.isfinite(tempo).all() and np.isfinite(nv):
                partes.append((area, y.index[i], nv, passado / nv, (tempo - 25) / 5, fixas[i], y.iloc[i].to_numpy() / nv))
    area, dia, nivel, passado, tempo, fixas, alvo = zip(*partes)
    return {"area": np.array(area), "dia": np.array(dia, dtype="datetime64[D]"), "nivel": np.array(nivel), "passado": np.array(passado, "f4"),
            "tempo": np.array(tempo, "f4"), "fixas": np.array(fixas, "f4"), "alvo": np.array(alvo, "f4")}


class Rede(nn.Module):
    """Parte da média dos dois últimos dias iguais da semana e aprende a correção."""

    def __init__(self, fixas, largura=192):
        super().__init__()
        self.curvas = nn.Sequential(nn.Conv1d(PASSADO + 4, 64, 5, padding=2, padding_mode="circular"), nn.GELU(),
                                    nn.Conv1d(64, 32, 5, padding=2, padding_mode="circular"), nn.GELU(), nn.Flatten())
        self.saida = nn.Sequential(nn.Linear(32 * 24 + fixas, largura), nn.GELU(), nn.Dropout(0.15), nn.Linear(largura, largura), nn.GELU(),
                                   nn.Dropout(0.15), nn.Linear(largura, 24))

    def forward(self, passado, tempo, fixas):
        # a janela termina a 2 dias do alvo: o mesmo dia da semana são as linhas -6 e -13
        base = (passado[:, -6] + passado[:, -13]) / 2
        return base + self.saida(torch.cat([self.curvas(torch.cat([passado, tempo], 1)), fixas], 1))


def treinar(e, ate):
    """Só com dias cuja carga já era conhecida em `ate`."""
    uso = torch.tensor(np.flatnonzero(np.isfinite(e["alvo"]).all(axis=1) & (e["dia"] < np.datetime64(pd.Timestamp(ate).date()))))
    passado, tempo, fixas, alvo = (torch.tensor(e[c]) for c in ("passado", "tempo", "fixas", "alvo"))
    passos, redes = EPOCAS * (len(uso) // LOTE + 1), []
    for s in range(SEMENTES):
        torch.manual_seed(s)
        rede = Rede(fixas.shape[1])
        otimo = torch.optim.AdamW(rede.parameters(), 2e-3, weight_decay=1e-2)
        ritmo = torch.optim.lr_scheduler.OneCycleLR(otimo, 2e-3, total_steps=passos)
        for _ in range(passos):
            i = uso[torch.randint(len(uso), (LOTE,))]
            ruido = 1 + 0.01 * torch.randn(LOTE, PASSADO, 1)
            perda = (rede(passado[i] * ruido, tempo[i], fixas[i]) - alvo[i]).abs().mean()
            otimo.zero_grad()
            perda.backward()
            otimo.step()
            ritmo.step()
        redes.append(rede.eval())
    return redes


def prever(redes, e, de, ate):
    """Dias de `de` a `ate`, sem incluir `ate`. Uma linha por área, dia e hora."""
    uso = np.flatnonzero((e["dia"] >= np.datetime64(pd.Timestamp(de).date())) & (e["dia"] < np.datetime64(pd.Timestamp(ate).date())))
    with torch.no_grad():
        entrada = [torch.tensor(e[c][uso]) for c in ("passado", "tempo", "fixas")]
        p = torch.stack([r(*entrada) for r in redes]).mean(0).numpy() * e["nivel"][uso][:, None]
    return pd.DataFrame({"area": np.repeat(e["area"][uso], 24), "dia": np.repeat(e["dia"][uso], 24).astype("datetime64[us]"),
                         "hora_n": np.tile(np.arange(24), len(uso)), "rede": p.ravel()})
