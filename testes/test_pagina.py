"""Abre a página pronta, usa os controles e confere a tela contra o registro. Rodar: python testes/test_pagina.py"""
import json
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

RAIZ = Path(__file__).resolve().parent.parent


def main():
    ler = lambda n: json.loads((RAIZ / "registro" / n).read_text(encoding="utf-8"))
    a, prev = ler("avaliacao.json"), json.loads(sorted((RAIZ / "registro" / "previsoes").glob("*.json"))[-1].read_text(encoding="utf-8"))
    br = lambda v, c: f"{v * 100:.{c}f}%".replace(".", ",")
    with sync_playwright() as p:
        nav = p.chromium.launch(channel="chrome")
        for largura, altura in ((1707, 930), (390, 844)):
            t, erros = nav.new_page(viewport={"width": largura, "height": altura}, reduced_motion="reduce"), []
            t.on("pageerror", lambda e: erros.append(str(e)))
            t.goto((RAIZ / "site" / "index.html").as_uri())
            assert br(a["erro"]["modelo"], 2) in t.inner_text("#notaMes") and br(a["erro"]["ons"], 2) in t.inner_text("#notaMes")
            assert br(a["por_tipo_de_dia"]["feriado"]["modelo"], 1) in t.text_content("#tipos svg >> nth=0")
            pico = f"{max(prev['areas']['S']['previsto']):,}".replace(",", ".")
            assert pico in t.inner_text("#tabela tr[data-linha=S]")
            antes = t.inner_text("#placar")
            t.click("[data-area=S]")
            assert t.inner_text("#placar") != antes and t.get_attribute("[data-area=S]", "aria-pressed") == "true"
            assert t.is_disabled("#depois")
            t.click("#antes")
            assert t.is_enabled("#depois") and len(re.findall(r"\d\d/\d\d", t.inner_text("#semana"))) == 2
            for _ in range(60):
                if t.is_disabled("#antes"):
                    break
                t.click("#antes")
            assert t.inner_text("#semana").startswith("01/01") and "NaN" not in t.inner_html("body")
            t.hover("#curva svg", position={"x": 200, "y": 120})
            assert "modelo" in t.inner_text("#dica")
            for agora, vencida in ((prev["dia"] + "T12:00:00-03:00", False), (prev["dia"] + "T23:59:00-03:00", False), ("2099-01-01T12:00:00-03:00", True)):
                r = nav.new_page()
                r.clock.set_fixed_time(agora)
                r.goto((RAIZ / "site" / "index.html").as_uri())
                assert ("amanhã" not in r.inner_text("h1")) == vencida == r.inner_text("#tituloAmanha").startswith("Última previsão"), agora
                r.close()
            assert t.evaluate("document.documentElement.scrollWidth") <= largura and not erros, erros
            print(f"{largura}x{altura}: ok")
        nav.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
