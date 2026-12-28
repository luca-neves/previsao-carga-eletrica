"""O modelo que vai ao ar: média simples entre a árvore e a rede. As duas erram de jeitos diferentes, e a média erra menos."""
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from carga import arvore, rede
from carga.variaveis import montar


@dataclass
class Base:
    """As duas formas da mesma base: uma linha por hora para a árvore, um dia por exemplo para a rede."""
    t: pd.DataFrame
    exemplos: dict


def preparar(horas):
    t = montar(horas)
    return Base(t, rede.montar_exemplos(horas, t))


@dataclass
class Conjunto:
    arvore: lgb.Booster
    redes: list

    def prever(self, base, de, ate):
        """Quando falta dia no passado, a rede não tem o que ler e vale só a árvore (`rede` sai vazia nessas linhas)."""
        t = base.t[(base.t["dia"] >= pd.Timestamp(de)) & (base.t["dia"] < pd.Timestamp(ate))]
        p = arvore.prever(self.arvore, t).rename(columns={"previsto": "arvore"})
        p = p.merge(rede.prever(self.redes, base.exemplos, de, ate), on=["area", "dia", "hora_n"], how="left")
        return p.assign(previsto=p[["arvore", "rede"]].mean(axis=1))

    def salvar(self, pasta):
        pasta.mkdir(parents=True, exist_ok=True)
        self.arvore.save_model(str(pasta / "arvore.txt"))
        np.savez_compressed(pasta / "redes.npz", **{f"{i}/{k}": v.numpy() for i, r in enumerate(self.redes) for k, v in r.state_dict().items()})


def abrir(pasta):
    pesos = np.load(pasta / "redes.npz")
    redes = []
    for i in range(1 + max(int(k.split("/")[0]) for k in pesos.files)):
        estado = {k.split("/")[1]: torch.tensor(pesos[k]) for k in pesos.files if k.startswith(f"{i}/")}
        r = rede.Rede(estado["saida.0.weight"].shape[1] - 32 * 24)
        r.load_state_dict(estado)
        redes.append(r.eval())
    return Conjunto(lgb.Booster(model_file=str(pasta / "arvore.txt")), redes)


def treinar(base, ate):
    return Conjunto(arvore.treinar(base.t, ate), rede.treinar(base.exemplos, ate))
