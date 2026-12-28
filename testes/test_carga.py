"""Testes sem rede, sobre uma base sintética. Rodar: python -m pytest -q testes"""
import json

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from carga import AREAS, api, coletar, conjunto, diario, incerteza, portao, rede, vigiar
from carga.variaveis import COLUNAS, calendario, montar

HOJE = pd.Timestamp("2025-07-10")
rede.EPOCAS, rede.SEMENTES = 2, 2       # aqui interessa o encaixe das peças, não a qualidade da rede


@pytest.fixture(scope="session")
def horas():
    """200 dias de carga com ritmo de dia, de semana e de temperatura, mais ruído."""
    sorte, partes = np.random.default_rng(1), []
    for i, area in enumerate(AREAS):
        h = pd.date_range("2025-01-01", HOJE + pd.Timedelta(days=2), freq="h", inclusive="left")
        temp = 24 + 5 * np.sin((h.hour - 9) / 24 * 2 * np.pi) + np.repeat(sorte.normal(0, 3, len(h) // 24), 24)
        carga = 10_000 * (i + 1) * (1 + 0.2 * np.sin((h.hour - 8) / 24 * 2 * np.pi) - 0.12 * (h.day_of_week >= 5) + 0.01 * (temp - 24))
        carga = carga * (1 + sorte.normal(0, 0.01, len(h)))
        partes.append(pd.DataFrame({"area": area, "hora": h, "verificada": carga, "programada": carga * 0.98, "temperatura": temp}))
    t = pd.concat(partes, ignore_index=True)
    t.loc[t["hora"] >= HOJE, "verificada"] = np.nan
    return t


# ---------- variáveis ----------
def test_variaveis_do_dia_nao_mudam_com_a_carga_da_vespera_em_diante(horas):
    dia = pd.Timestamp("2025-06-20")
    outra = horas.copy()
    outra.loc[outra["hora"] >= dia - pd.Timedelta(days=1), "verificada"] *= 3     # o que ainda não se sabe na emissão
    a, b = (t[t["dia"] == dia].sort_values(["area", "hora_n"])[COLUNAS].reset_index(drop=True) for t in (montar(horas), montar(outra)))
    pd.testing.assert_frame_equal(a, b)


def test_exemplo_da_rede_nao_muda_com_a_carga_da_vespera_em_diante(horas):
    dia = pd.Timestamp("2025-06-20")
    outra = horas.copy()
    outra.loc[outra["hora"] >= dia - pd.Timedelta(days=1), "verificada"] *= 3
    a, b = (rede.montar_exemplos(h, montar(h)) for h in (horas, outra))
    uso = a["dia"] == dia.to_datetime64()
    assert uso.sum() == len(AREAS)
    for c in ("passado", "tempo", "fixas", "nivel"):
        np.testing.assert_array_equal(a[c][uso], b[c][uso])
    # o mesmo dia da semana anterior tem de ser a linha -6 do passado, que é a base da rede
    s = horas[horas["area"] == "S"].set_index("hora")["verificada"]
    i = np.flatnonzero(uso & (a["area"] == "S"))[0]
    np.testing.assert_allclose(a["passado"][i][-6] * a["nivel"][i], s["2025-06-13"].to_numpy(), rtol=1e-5)


def test_defasagens_batem_com_a_conta_feita_a_mao(horas):
    t = montar(horas)
    l = t[(t["area"] == "S") & (t["dia"] == "2025-06-20") & (t["hora_n"] == 18)].iloc[0]
    s = horas[horas["area"] == "S"].set_index("hora")["verificada"]
    nivel = s["2025-06-12":"2025-06-18"].mean()
    assert l["nivel"] == pytest.approx(nivel)
    assert l["l2"] == pytest.approx(s["2025-06-18 18:00"] / nivel)
    assert l["l7"] == pytest.approx(s["2025-06-13 18:00"] / nivel)


def test_calendario_marca_carnaval_e_ignora_ponto_facultativo_fraco():
    c = calendario(pd.date_range("2026-01-01", "2026-12-31"))
    assert c.loc["2026-02-17", "feriado"] == 1 and c.loc["2026-09-07", "feriado"] == 1
    assert c.loc["2026-10-28", "feriado"] == 0 and c.loc["2026-03-11", "feriado"] == 0
    assert c.loc["2026-09-06", "vespera"] == 1 and c.loc["2026-09-08", "depois"] == 1


# ---------- coleta ----------
class Cliente:
    def __init__(self, *respostas):
        self.respostas = list(respostas)

    def get(self, url, params):
        codigo, corpo = self.respostas.pop(0)
        return httpx.Response(codigo, json=corpo, request=httpx.Request("GET", url))


def meia_hora(quando, valor):
    return {"din_referenciautc": quando, "val_cargaglobal": valor}


def test_hora_do_ons_vira_hora_de_brasilia():
    c = Cliente((200, [meia_hora("2025-06-01T03:30:00.000Z", 1000), meia_hora("2025-06-01T04:00:00.000Z", 1100)]))
    s = coletar.carga_do_ons(c, "S", "2025-06-01", "2025-06-01", "verificada")
    assert s.to_dict() == {pd.Timestamp("2025-06-01 00:00"): 1050.0}


def test_hora_incompleta_e_valor_fora_do_contrato_nao_viram_carga(capsys):
    c = Cliente((200, [meia_hora("2025-06-01T03:30:00.000Z", 1000), meia_hora("2025-06-01T04:00:00.000Z", 0),
                       meia_hora("2025-06-01T04:30:00.000Z", 1000), meia_hora("2025-06-01T05:00:00.000Z", 1200)]))
    s = coletar.carga_do_ons(c, "S", "2025-06-01", "2025-06-01", "verificada")
    assert s.to_dict() == {pd.Timestamp("2025-06-01 01:00"): 1100.0}
    assert "1 linhas fora do contrato" in capsys.readouterr().err


def test_excesso_de_pedidos_espera_e_tenta_de_novo(monkeypatch):
    esperas = []
    monkeypatch.setattr(coletar.time, "sleep", esperas.append)
    assert coletar.pedir(Cliente((429, {}), (200, [1])), "https://exemplo.test") == [1]
    assert esperas == [61]
    with pytest.raises(coletar.FalhaNaColeta):
        coletar.pedir(Cliente(*[(500, {})] * 5), "https://exemplo.test")


# ---------- faixa ----------
@pytest.fixture(scope="session")
def erros():
    sorte = np.random.default_rng(3)
    t = pd.MultiIndex.from_product([["S", "N"], pd.date_range("2025-01-01", periods=150), range(24)], names=["area", "dia", "hora_n"]).to_frame(index=False)
    t["previsto"] = 1000.0
    t["carga"] = 1000 * (1 + sorte.normal(0, np.where(t["area"] == "S", 0.05, 0.01)))
    return t


def test_faixa_cobre_perto_de_90_por_cento_e_cada_area_tem_a_sua(erros):
    f = incerteza.faixas_no_passado(erros)
    dentro = ((f["carga"] >= f["baixo"]) & (f["carga"] <= f["alto"])).groupby(f["area"]).mean()
    assert dentro.between(0.87, 0.94).all()
    largura = (f["alto"] - f["baixo"]).groupby(f["area"]).mean()
    assert largura["S"] > 3 * largura["N"]


def test_faixa_do_passado_nao_usa_erro_que_ainda_nao_se_conhecia(erros):
    dia = pd.Timestamp("2025-04-10")
    outra = erros.copy()
    outra.loc[outra["dia"] >= dia - pd.Timedelta(days=1), "carga"] *= 2
    a, b = (f.loc[f["dia"] == dia, ["baixo", "alto"]].reset_index(drop=True) for f in map(incerteza.faixas_no_passado, (erros, outra)))
    assert len(a) == 48
    pd.testing.assert_frame_equal(a, b)


# ---------- portão ----------
def com_erro(erros, tamanho, semente):
    return erros.assign(previsto=erros["carga"] * (1 + np.random.default_rng(semente).normal(0, tamanho, len(erros))))


def test_portao_so_da_certeza_a_quem_e_melhor(erros):
    e = erros[erros["dia"] < "2025-01-29"]
    pior, melhor = com_erro(e, 0.03, 1), com_erro(e, 0.02, 2)
    assert portao.chance_de_ser_melhor(pior, melhor) > 0.99
    assert portao.chance_de_ser_melhor(melhor, pior) < 0.01
    assert portao.chance_de_ser_melhor(pior, pior) == 0       # igual não é melhor
    with pytest.raises(ValueError):
        portao.chance_de_ser_melhor(pior[pior["dia"] < "2025-01-10"], melhor)


def test_desafiante_nao_treina_com_os_dias_da_prova(horas):
    ates, base = [], conjunto.preparar(horas)
    espiao = lambda b, ate: ates.append(pd.Timestamp(ate)) or conjunto.treinar(b, ate)
    atual, _ = portao.disputar(None, base, HOJE - pd.Timedelta(days=60), espiao)
    ates.clear()
    _, relato = portao.disputar(atual, base, HOJE, espiao)
    assert ates[0] < HOJE - pd.Timedelta(days=portao.DIAS_DE_PROVA)
    assert relato["trocou"] == (relato["chance_de_ser_melhor"] >= portao.CERTEZA)


# ---------- conjunto ----------
def test_modelo_gravado_e_reaberto_preve_igual_e_e_a_media_dos_dois(horas, tmp_path):
    base, dia = conjunto.preparar(horas), HOJE - pd.Timedelta(days=3)
    m = conjunto.treinar(base, dia)
    m.salvar(tmp_path)
    a, b = (x.prever(base, dia, HOJE) for x in (m, conjunto.abrir(tmp_path)))
    pd.testing.assert_frame_equal(a, b)
    np.testing.assert_allclose(a["previsto"], (a["arvore"] + a["rede"]) / 2)
    assert len(a) == 3 * 24 * len(AREAS) and a["previsto"].notna().all()


def test_rede_e_arvore_so_aprendem_ate_a_data_de_corte(horas):
    corte = pd.Timestamp("2025-05-01")
    outra = horas.copy()
    outra.loc[outra["hora"] >= corte, "verificada"] *= 2
    a, b = (conjunto.treinar(conjunto.preparar(h), corte) for h in (horas, outra))
    base = conjunto.preparar(horas)
    pd.testing.assert_frame_equal(a.prever(base, corte, HOJE), b.prever(base, corte, HOJE))


def test_sem_historico_para_a_rede_vale_a_arvore(horas):
    furada = horas.copy()
    furada.loc[(furada["area"] == "N") & (furada["hora"] == "2025-06-25 10:00"), "verificada"] = np.nan
    base = conjunto.preparar(furada)
    p = conjunto.treinar(base, "2025-06-28").prever(base, "2025-06-30", "2025-07-01")
    norte = p["area"] == "N"
    assert p.loc[norte, "rede"].isna().all() and p.loc[~norte, "rede"].notna().all()
    np.testing.assert_allclose(p.loc[norte, "previsto"], p.loc[norte, "arvore"])


# ---------- vigilância ----------
def emitidas(erros, vies=0.0):
    p = erros[erros["dia"] < "2025-02-10"]
    return p.assign(previsto=p["previsto"] * (1 + vies), baixo=850.0 * (1 + vies), alto=1150.0 * (1 + vies))


def horas_cheias():
    return pd.DataFrame({"hora": pd.date_range("2025-02-01", "2025-02-12", freq="h"), "verificada": 1.0, "temperatura": 1.0})


def test_vigilancia_calada_quando_esta_bem_e_avisa_quando_nao_esta(erros):
    bom = vigiar.saude(emitidas(erros), horas_cheias(), 0.03)
    assert bom["alertas"] == []
    ruim = vigiar.saude(emitidas(erros, 0.25), horas_cheias(), 0.03)
    assert len(ruim["alertas"]) == 3
    buraco = horas_cheias()
    buraco.loc[buraco["hora"] == "2025-02-08 10:00", "temperatura"] = np.nan
    assert vigiar.saude(emitidas(erros), buraco, 0.03)["alertas"] == ["1 valores faltando na última semana"]


# ---------- rotina e API ----------
@pytest.fixture()
def registro(tmp_path, horas):
    t = horas[(horas["hora"] >= "2025-05-01") & (horas["hora"] < HOJE)]
    pd.DataFrame({"area": t["area"], "dia": t["hora"].dt.normalize(), "hora_n": t["hora"].dt.hour, "carga": t["verificada"],
                  "com portão": t["verificada"] * np.random.default_rng(5).normal(1, 0.02, len(t))}).to_parquet(tmp_path / "simulacao.parquet")
    return tmp_path


def test_rotina_emite_uma_vez_e_nao_reescreve(registro, horas):
    destino, situacao = diario.rodar(HOJE, horas, registro)
    d = json.loads(destino.read_text(encoding="utf-8"))
    assert d["dia"] == "2025-07-11" and d["ultimo_dia_de_carga"] == "2025-07-09" and situacao["versao"] == 1
    assert all(len(v["previsto"]) == 24 and all(b < p < a for b, p, a in zip(v["baixo"], v["previsto"], v["alto"])) for v in d["areas"].values())
    antes = destino.read_text(encoding="utf-8")
    diario.rodar(HOJE, horas.assign(temperatura=horas["temperatura"] + 5), registro)
    assert destino.read_text(encoding="utf-8") == antes


def test_rotina_recusa_quando_falta_a_carga_de_ontem(registro, horas):
    furada = horas.copy()
    furada.loc[(furada["area"] == "N") & (furada["hora"] == HOJE - pd.Timedelta(hours=5)), "verificada"] = np.nan
    with pytest.raises(coletar.FalhaNaColeta):
        diario.rodar(HOJE, furada, registro)
    assert not (registro / "previsoes").exists()


def test_refazer_um_dia_antigo_ignora_o_que_veio_depois(registro, horas):
    dia = pd.Timestamp("2025-07-01")
    futuro = horas.copy()
    futuro.loc[futuro["hora"] >= dia, "verificada"] *= 2
    a = json.loads(diario.rodar(dia, horas, registro)[0].read_text(encoding="utf-8"))["areas"]
    assert diario.rodar(dia, horas, registro)[1]["previsoes_conferidas"] == 0     # a de amanhã ainda não aconteceu
    for arquivo in [*registro.glob("previsoes/*"), *registro.glob("modelo/*"), registro / "versoes.json"]:
        arquivo.unlink()
    b = json.loads(diario.rodar(dia, futuro, registro)[0].read_text(encoding="utf-8"))["areas"]
    assert a == b


def test_api_le_o_registro_e_da_503_com_alerta(registro, horas, monkeypatch):
    monkeypatch.setattr(api, "REGISTRO", registro)
    c = TestClient(api.app)
    assert c.get("/previsoes/ultima").status_code == 404
    diario.rodar(HOJE, horas, registro)
    assert c.get("/previsoes").json() == ["2025-07-11"]
    assert list(c.get("/previsoes/ultima?area=S").json()["areas"]) == ["S"]
    assert c.get("/previsoes/2020-01-01").status_code == 404 and c.get("/previsoes/ontem").status_code == 422
    assert c.get("/saude").status_code == 200
    diario.gravar_json(registro / "saude.json", {"alertas": ["erro da semana"], "medidas": {}})
    assert c.get("/saude").status_code == 503
