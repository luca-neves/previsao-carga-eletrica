# Previsão da carga elétrica do Brasil

Um modelo em operação: todo dia coleta, prevê o consumo de energia do dia seguinte, confere o que previu e decide se deve ser trocado. A régua é a previsão oficial do ONS, o operador do sistema elétrico.

![Semana prevista e real, previsão de amanhã por área, erro por mês, dias em que o modelo perde e disputas de troca](docs/pagina.png)

## O resultado de 2026

Refiz 2026 dia a dia, de 1º de janeiro a 24 de dezembro, só com o que se sabia na véspera. O erro é a soma das diferenças dividida pelo consumo do país.

| Previsão | Erro |
|---|---|
| Repetir o mesmo dia da semana anterior | 3,89% |
| ONS, como publicada | 2,25% |
| ONS, corrigida pelo desvio médio dela | 1,90% |
| **Este modelo** | **1,61%** |

- **Contra o ONS publicado:** erra 0,63 ponto a menos (intervalo de 95%: 0,47 a 0,82, reamostrando semanas inteiras).
- **Contra o ONS corrigido:** 0,29 ponto a menos (0,15 a 0,42). Esta é a comparação mais dura: o ONS prevê em média 1,57% abaixo do consumo, e tirar esse desvio já melhora a previsão dele. O operador prevê para manter o sistema seguro, e errar para um lado pode ter custo diferente de errar para o outro.
- **Em feriado, o modelo perde:** 4,39% contra 3,34% do ONS, em 13 dias. Em véspera e recesso também: 2,37% contra 2,04%. São poucos exemplos por ano, e cada feriado cai num dia da semana diferente. Testei usar o perfil de domingo na árvore, decidindo só com dados de 2025: continuou atrás do ONS, e ficou fora.
- **A faixa de 90% conteve 90,0% das horas.** O pior mês foi novembro, com 83,9%.

## Rede neural ou árvore?

As duas. Uma árvore (LightGBM) e uma rede com convolução sobre os 14 últimos dias preveem a mesma coisa, e a previsão é a média.

| Refeito todo mês | Ensaio, jul. a dez. de 2025 | Prova, 2026 |
|---|---|---|
| Árvore | 1,62% | 1,79% |
| Rede | 1,59% | 1,62% |
| **Média das duas** | **1,51%** | **1,60%** |

Escolhi a média olhando só o ensaio, e a escolha foi gravada no git antes de abrir 2026. Na prova, a média erra 0,19 ponto a menos que a árvore (0,14 a 0,25); contra a rede sozinha a diferença é pequena. A árvore também segura a previsão quando falta dado: sem os 14 dias completos, a rede não roda e vale só a árvore.

## Trocar o modelo vale a pena?

A cada mês, um modelo novo é treinado sem ver os últimos 28 dias e disputa esses dias com o que está no ar. Só entra se errar menos em 90% das reamostragens de dias.

| Política | Trocas em 17 disputas | Erro em 2026 |
|---|---|---|
| Nunca trocar | 0 | 1,66% |
| Trocar com disputa | 5 | 1,61% |
| Trocar todo mês | 17 | 1,60% |

Com 5 trocas o erro fica quase igual ao de 17. Cada troca evitada é uma chance a menos de colocar um modelo defeituoso no ar.

## Como funciona

```
ONS + Open-Meteo → coletar → variáveis → conjunto → faixa → previsão do dia seguinte → API e página
                                            ↑                      ↓
                                         disputa  ←  vigilância (erro, desvio, faixa, falta de dado)
```

| Peça | O que faz |
|---|---|
| `carga/coletar.py` | Busca carga e tempo, valida cada linha, junta as meias horas e retoma de onde parou |
| `carga/variaveis.py` | Monta as variáveis só com o que se conhece na manhã da véspera |
| `carga/arvore.py` | LightGBM sobre a razão entre a carga da hora e o nível da última semana |
| `carga/rede.py` | Rede em PyTorch que lê os 14 últimos dias e devolve as 24 horas de uma vez |
| `carga/conjunto.py` | Média das duas, gravada e reaberta como um modelo só |
| `carga/incerteza.py` | Faixa de 90% tirada dos erros recentes, por área e hora |
| `carga/portao.py` | Disputa entre o modelo atual e o novo |
| `carga/vigiar.py` | Alerta de erro, desvio, faixa furada e dado faltando |
| `carga/diario.py` | A rotina do dia. Previsão emitida nunca é reescrita |
| `carga/api.py` | Previsões, versões do modelo e saúde, que responde 503 com alerta aberto. O contêiner leva só ela |

**Sem olhar o futuro.** A temperatura usada é a que estava prevista 48 horas antes de cada hora, no treino e na prova. Usar a temperatura medida, atalho comum em projeto de previsão, daria um erro que não se repete na operação.

## Rodar

```
pip install -r requirements.txt
python -m carga.diario                 # coleta e emite a previsão de amanhã
python -m carga.pagina                 # atualiza site/index.html
uvicorn carga.api:app                  # API em http://localhost:8000/docs
docker build -t carga . && docker run -p 8000:8000 carga
```

Refazer os números deste texto: `python -m carga.simular` (cerca de 9 minutos) e depois `python -m carga.avaliar`.

## Conferência

```
python -m pytest -q testes/test_carga.py   # 19 testes, sem internet
python testes/sabotar.py                   # devolve 19 erros ao código; todos têm de ser pegos
python testes/conferir.py                  # refaz os números em SQL, direto na base coletada
python testes/test_pagina.py               # usa a página no PC e no celular (precisa do Playwright)
```

## Limites

- A carga do histórico é a já revisada pelo ONS. No dia a dia chega a versão preliminar, então o erro em operação pode ser maior que o da simulação.
- Não sei a que horas o ONS fecha a previsão dele; ela pode usar informação mais nova que a deste modelo.
- As previsões emitidas de verdade começam em 26/12/2026; a primeira saiu da versão 1, só com a árvore. Até haver sete dias conferidos, a vigilância não dá parecer.

## Fontes

[ONS](https://dados.ons.org.br/), carga verificada e programada. [Open-Meteo](https://open-meteo.com/), previsão do tempo arquivada ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); a API gratuita é para uso não comercial). Código com licença MIT.
