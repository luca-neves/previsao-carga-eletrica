"""Devolve cada erro ao código, numa cópia, e confere que algum teste cai. Rodar: python testes/sabotar.py"""
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
ERROS = [
    ("usa a carga da véspera, que ainda não fechou", "variaveis.py", "DEFASAGEM = 2 ", "DEFASAGEM = 1 "),
    ("defasagem de um dia no lugar de dois", "variaveis.py", '"l2": y.shift(2)', '"l2": y.shift(1)'),
    ("lê o horário do ONS como se fosse o começo da meia hora", "coletar.py", "fim - timedelta(minutes=30)", "fim"),
    ("aceita hora com metade dos dados", "coletar.py", 'g["size"] == 2', 'g["size"] >= 1'),
    ("desiste no primeiro excesso de pedidos", "coletar.py", "if r.status_code == 429:", "if False:"),
    ("rede enxerga a carga da véspera", "rede.py", "y.iloc[i - DEFASAGEM - PASSADO + 1:i - DEFASAGEM + 1]", "y.iloc[i - PASSADO:i]"),
    ("faixa calculada com erro do futuro", "incerteza.py", 'd - np.timedelta64(2, "D")', 'd + np.timedelta64(2, "D")'),
    ("faixa única para todas as áreas", "incerteza.py", '"largura")\n\n\ndef com', '"largura") * 0 + float(r.quantile(COBERTURA))\n\n\ndef com'),
    ("desafiante treina com os dias da prova", "portao.py", "treinar(base, inicio - pd.Timedelta(days=1))", "treinar(base, hoje)"),
    ("rede treina com dias depois do corte", "rede.py", '.all(axis=1) & (e["dia"] < np.datetime64(pd.Timestamp(ate).date()))', ".all(axis=1)"),
    ("árvore treina com dias depois do corte", "arvore.py", 'd[(d["dia"] < pd.Timestamp(ate)) & d["alvo"].notna()]', 'd[d["alvo"].notna()]'),
    ("previsão vazia quando a rede não tem histórico", "conjunto.py", ".mean(axis=1))", ".mean(axis=1, skipna=False))"),
    ("reabre só a primeira das redes", "conjunto.py", 'for i in range(1 + max(int(k.split("/")[0]) for k in pesos.files)):', "for i in range(1):"),
    ("portão compara ao contrário", "portao.py", ".sum(axis=1) < 0)", ".sum(axis=1) > 0)"),
    ("previsão já emitida é reescrita", "diario.py", "if not destino.exists():", "if True:"),
    ("refazer um dia antigo enxerga o futuro", "diario.py", 'horas.loc[horas["hora"] >= hoje, "verificada"] = float("nan")', "pass"),
    ("emite mesmo com buraco na carga de ontem", "diario.py", 'or alvo["l2"].isna().any() or alvo["nivel"].isna().any()', ""),
    ("vigilância não olha o viés para baixo nem para cima", "vigiar.py", 'if abs(medidas["vies_14_dias"]) > ', "if 0 > "),
    ("API responde 200 com alerta aberto", "api.py", 'if s["alertas"]:', "if False:"),
]


def sabotar(erro):
    nome, arquivo, certo, errado = erro
    with tempfile.TemporaryDirectory() as pasta:
        copia = Path(pasta)
        for d in ("carga", "testes"):
            shutil.copytree(RAIZ / d, copia / d, ignore=shutil.ignore_patterns("__pycache__"))
        alvo = copia / "carga" / arquivo
        texto = alvo.read_text(encoding="utf-8")
        if texto.count(certo) != 1:
            return nome, f"trecho aparece {texto.count(certo)} vezes: sabotagem desatualizada"
        alvo.write_text(texto.replace(certo, errado), encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "testes/test_carga.py", "-p", "no:cacheprovider"], cwd=copia,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        caiu = [l.split("::")[1].split(" ")[0] for l in r.stdout.splitlines() if l.startswith("FAILED")]
        return nome, caiu[0] if r.returncode == 1 and caiu else None


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    # com a suíte já falhando, toda sabotagem pareceria pega
    if subprocess.run([sys.executable, "-m", "pytest", "-q", "testes/test_carga.py", "-p", "no:cacheprovider"], cwd=RAIZ, capture_output=True).returncode:
        sys.exit("A suíte falha sem sabotagem: conserte antes.")
    with ThreadPoolExecutor(4) as fila:
        resultado = list(fila.map(sabotar, ERROS))
    for nome, teste in resultado:
        print("PEGO  " if teste and teste.startswith("test_") else "PASSOU", nome, "->", teste)
    pegos = sum(bool(t and t.startswith("test_")) for _, t in resultado)
    print(f"{pegos} de {len(ERROS)} erros pegos")
    sys.exit(pegos != len(ERROS))
