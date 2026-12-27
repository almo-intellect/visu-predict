# VISU Predict

[English](README.md) · **Português (Portugal)**

[![CI](https://github.com/almo-intellect/visu-predict/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/almo-intellect/visu-predict/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![Licença: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/almo-intellect/visu-predict/blob/main/notebooks/quickstart_colab.ipynb)
[![Modelos no Hugging Face](https://img.shields.io/badge/Hugging%20Face-modelos-FFD21E?logo=huggingface)](https://huggingface.co/almointellect/visu-predict)
[![Demonstração no Hugging Face](https://img.shields.io/badge/Hugging%20Face-demo-FFD21E?logo=huggingface)](https://huggingface.co/spaces/almointellect/visu-predict-demo)

**Previsão de tráfego para redes de sensores rodoviários.** O VISU Predict lê a última hora
de leituras de cada sensor (12 passos de 5 minutos) e prevê a hora seguinte para todos ao
mesmo tempo. O melhor modelo é o **V20**: duas redes que funcionam como uma só, um
Transformer espácio-temporal (V19) e uma rede que segue o grafo da rede viária (D2STGNN).

| Objetivo | Onde |
|---|---|
| **usar o melhor modelo** | [três linhas de Python ou um comando](#usar-o-melhor-modelo) |
| **treiná-lo na sua rede viária** | [dois ficheiros e dois comandos](#treinar-na-sua-rede-viária) |
| prever a cada cinco minutos no seu próprio serviço | [um ficheiro e uma função](#uma-previsão-a-cada-cinco-minutos) |
| experimentar sem instalar nada | a [demonstração](https://huggingface.co/spaces/almointellect/visu-predict-demo) no browser ou o [início rápido no Colab](https://colab.research.google.com/github/almo-intellect/visu-predict/blob/main/notebooks/quickstart_colab.ipynb) |
| integrar as redes noutro projeto | [as redes como módulos PyTorch](#as-redes-no-seu-código) |
| comparar com outros modelos | [resultados](#resultados-em-resumo), [tabela classificativa](#tabela-classificativa), [todos os números](docs/results.md) |

As páginas de documentação ligadas a partir desta estão em inglês. Em português há também uma
[página interativa sobre o que se passa dentro das redes](https://visu.almo.co.mz/estudos/predict).

## Usar o melhor modelo

```bash
pip install "visu-predict @ git+https://github.com/almo-intellect/visu-predict"
visu-predict download --datasets METR-LA        # leituras para experimentar: quatro meses, 73 MB, para ./data
```

```python
import pandas as pd
from visu_predict import V20

model = V20.from_pretrained("METR-LA")          # Los Angeles; "PEMS-BAY" é a área da baía de São Francisco
readings = pd.read_csv("data/METR-LA.csv", index_col=0, parse_dates=True)
table = model.forecast(readings, at="2012-06-20 17:00")      # 12 linhas, das 17:05 às 18:00, e uma coluna por sensor, em mph
```

O modelo vem do [Hugging Face](https://huggingface.co/almointellect/visu-predict) (7 MB; PEMS-BAY, 19 MB) e só é transferido uma vez.
Uma previsão demora cerca de um décimo de segundo num computador de secretária. O mesmo, na linha de comandos:

```bash
visu-predict forecast METR-LA --readings data/METR-LA.csv --at "2012-06-20 17:00" --out proxima_hora.csv
```

- **Leituras em tempo real?** Omita `at`: a previsão começa então a seguir à linha mais recente. O METR-LA precisa da última hora, o
  PEMS-BAY dos últimos 15 dias.
- **A tabela:** uma linha por cada cinco minutos (hora local na primeira coluna) e uma coluna por sensor, em mph (milhas por hora). As colunas
  têm os nomes que estão em `model.sensors`: números das estações no METR-LA, `0` a `324` no PEMS-BAY
  ([qual é qual](DATA.md#benchmark-datasets)). `0`, uma célula vazia ou uma linha em falta significam "sem leitura".
- **Outros sensores que não estes** precisam de um treino próprio, porque as redes aprendem as características de cada sensor. É o tema da
  secção seguinte.

## Treinar na sua rede viária

Ponha dois ficheiros em `data/`:

| Ficheiro | Conteúdo |
|---|---|
| `MYCITY.csv` | as suas leituras, em km/h ou em mph (os erros saem na mesma unidade): uma linha por cada cinco minutos, uma coluna por sensor, `0` ou vazio = sem leitura. Convém ter alguns meses. [Três linhas fazem-na a partir de uma exportação](DATA.md#making-the-table-of-readings) |
| `adj_MYCITY.npy` | o grafo da rede viária, [feito a partir de uma tabela de distâncias por estrada](DATA.md#making-the-road-graph) |

```bash
visu-predict train --dataset MYCITY --model v20 --run-name mycity                     # as duas redes, treinadas e testadas -> runs/mycity/
visu-predict forecast runs/mycity --readings data/MYCITY.csv --out proxima_hora.csv   # a hora que se segue à última linha
```

- **O resultado é bom?** O treino termina com uma tabela `TEST, V20`. `visu-predict baselines --dataset MYCITY` mostra a mesma tabela para dois
  métodos simples: repetir a última leitura e a leitura habitual a essa hora e nesse dia da semana. O V20 deve ter o MAE mais baixo. Foi testado
  em autoestradas dos EUA com 207 e 325 sensores; em ruas de cidade ou com poucos sensores, esta verificação é importante.
- **Sem grafo da rede viária?** Omita `--model v20`. Assim treina-se só o V19, que não precisa dele. Para prever com ele, crie primeiro um
  ficheiro a partir do treino: `visu-predict combine runs/mycity --out mycity.pt`. Depois, `visu-predict forecast mycity.pt --readings leituras.csv`.
- **Há pelo menos 15 dias de leituras antes de cada previsão?** Experimente também `--history-lags 288 2016` (um dia e uma semana em passos de
  cinco minutos): o V20 passa a ler também o dia e a semana anteriores e corrige as previsões com os últimos 14 dias. Isso ajudou no PEMS-BAY e
  não no METR-LA. Treine, pois, das duas formas com `--no-test`, cada uma com o seu `--run-name` (um segundo treino com o mesmo nome substitui
  o primeiro), fique com a que tiver o MAE médio mais baixo na tabela `VALIDATION, V20` e avalie essa com `visu-predict evaluate runs/<nome-do-treino> --split test`.
- **Só há poucas semanas de leituras?** Compensa partir de um modelo de uma rede grande: num
  [ensaio com a Cidade do Cabo](docs/results.md#in-another-city-cape-town-and-maputo), o erro baixou 15% com uma semana e 4% com duas.
  Os passos estão em [transferência para outra rede](docs/architecture.md#transfer-to-another-network).
- **Tempo e equipamento.** Um treino completo precisa de uma GPU. Numa A100 ou L4, com dados do tamanho do METR-LA, o V19 demora de uma a
  algumas horas e o V20 cerca do dobro. `python -c "import torch; print(torch.cuda.is_available())"` tem de mostrar `True`. Caso contrário,
  instale uma versão do PyTorch com CUDA ([pytorch.org](https://pytorch.org/get-started/locally/)), senão o treino corre no processador. Nessas
  placas, acrescente `--precision bf16`. Se não tiver GPU, pode treinar no Colab com o [notebook do benchmark](notebooks/benchmark_colab.ipynb),
  também com os seus dois ficheiros. Evite `--compile` por agora: com algumas versões do PyTorch,
  [estraga o treino](docs/architecture.md#training-with---compile).

Os formatos dos ficheiros estão em [DATA.md](DATA.md). A meteorologia e os feriados são entradas só do V19: o V20 recusa-os, e o `forecast` não
pode usar uma rede treinada com eles. A meteorologia não baixou o erro em nenhum dos dois benchmarks; comece sem ela.

## Uma previsão a cada cinco minutos

Copie `v20.pt` da pasta do treino para o seu servidor. Além do pacote, não é preciso mais nada, nem dados de treino nem GPU:

```python
from visu_predict import V20

model = V20.load("v20.pt")                      # uma vez, quando o serviço arranca

def next_hour(readings):                        # a cada cinco minutos: as últimas duas horas; com histórico, os últimos 16 dias
    table = readings.where(readings > 0).resample("5min").mean().rename(columns=str)    # junta também a hora que se repete no outono
    silent = [s for s in model.sensors if s not in table.columns]
    if len(silent) > len(model.sensors) / 2:    # tantos não podem estar sem leituras: as colunas têm outros nomes
        raise ValueError(f"faltam as colunas de {len(silent)} dos {len(model.sensors)} sensores, por exemplo {silent[0]!r}")
    return model.forecast(table.reindex(columns=model.sensors))                         # um sensor sem leituras fica com uma coluna vazia
```

Entregue mais linhas do que as necessárias: as mais antigas são ignoradas, mas uma tabela que comece demasiado tarde é recusada.
`V20.from_pretrained("METR-LA")` pode ocupar o lugar de `V20.load`.

## Resultados em resumo

MAE de teste em mph a 15 / 30 / 60 minutos (quanto menor, melhor), médias de treinos com sementes (seeds)
diferentes: três no V20 e no D2STGNN; no V19, cinco no METR-LA e três no PEMS-BAY.

| Modelo | METR-LA | PEMS-BAY |
|---|---|---|
| **V20** | **2,55 / 2,88 / 3,28** | **1,25 / 1,55 / 1,82** |
| **V20 com histórico** (ontem, semana anterior, últimos 14 dias) | | **1,23 / 1,50 / 1,73** |
| V19 sozinho | 2,64 / 2,95 / 3,33 | 1,30 / 1,60 / 1,87 |
| V19 sozinho, com histórico | | 1,27 / 1,53 / 1,75 |
| D2STGNN sozinho, treinado aqui | 2,56 / 2,91 / 3,35 | 1,26 / 1,57 / 1,86 |
| D2STGNN (VLDB 2022) | 2,56 / 2,90 / 3,35 | 1,24 / 1,55 / 1,85 |
| STAEformer (CIKM 2023) | 2,65 / 2,97 / 3,34 | 1,31 / 1,62 / 1,88 |
| Graph WaveNet (IJCAI 2019) | 2,69 / 3,07 / 3,53 | 1,30 / 1,63 / 1,95 |
| DCRNN (ICLR 2018) | 2,77 / 3,15 / 3,60 | 1,38 / 1,74 / 2,07 |
| V18 (modelo VISU anterior) | 3,64 / 3,79 / 4,11 | 2,15 / 2,24 / 2,39 |
| Repetir a última leitura | 4,02 / 5,09 / 6,80 | 1,59 / 2,17 / 3,04 |

- **Face ao V18:** o erro médio do V20 é 25% menor no METR-LA e 34% menor no PEMS-BAY, com cerca de dois terços dos
  parâmetros.
- **Face à literatura:** na média dos três erros, o V20 fica à frente de 23 dos 24 modelos individuais com revisão por
  pares e avaliação comparável no METR-LA (só o Traffic Transformer, de 2020, tem um erro menor) e, com histórico, à frente dos 34
  no PEMS-BAY. Como é a média de duas redes, não conta numa classificação de modelos individuais. Nessa, o V19 sozinho
  partilha o 9.º lugar no METR-LA.
- **Sem histórico,** a média de dois treinos do D2STGNN tem um erro médio
  [igual ou inferior](docs/results.md#which-models-to-average) ao do par do V20.
- **No Hugging Face:** [os modelos treinados](https://huggingface.co/almointellect/visu-predict), um ficheiro por rede viária, e os 17
  treinos por trás destes números.
- **Treinado de novo em dezembro de 2026.** Para o V19, a versão 0.2.0 indicava 2,70 / 3,01 / 3,38 e
  1,35 / 1,65 / 1,90, porque o `--compile` tinha
  [estragado o treino](docs/architecture.md#training-with---compile).

As tabelas completas (RMSE, MAPE, dispersão entre sementes), a comparação com os modelos
publicados, a classificação e as ablações estão em **[docs/results.md](docs/results.md)**. A
comparação do V19 com o estado da arte e as tentativas de o melhorar estão no
[estudo de dezembro de 2026](docs/research/2026-12-v19-vs-sota/README.md).

## Como funciona

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "rankSpacing": 32, "nodeSpacing": 40, "subGraphTitleMargin": {"top": 0, "bottom": 10}}}}%%
flowchart TB
    accTitle: Arquitetura do VISU Predict
    accDescr: As leituras da última hora entram em duas redes, o V19 e o D2STGNN, que segue também a rede viária. O V20 é a média das suas previsões para a hora seguinte. As leituras anteriores e uma correção com os últimos 14 dias são opcionais.

    H["<b>Leituras anteriores</b><br/>até 14 dias antes"]
    X["<b>Última hora</b><br/>12 leituras por sensor,<br/>hora, dia da semana"]
    R["<b>Rede viária</b><br/>ligações entre sensores"]

    subgraph V19["V19, atenção"]
        V1["<b>Um token por leitura</b><br/>com hora, dia e sensor"]
        V2["<b>Atenção temporal</b><br/>3 camadas, em cada sensor"]
        V3["<b>Atenção espacial</b><br/>3 camadas, em cada passo"]
        V4["<b>Camada de saída</b><br/>12 passos por sensor"]
        V1 ==> V2 ==> V3 ==> V4
    end

    subgraph D2["D2STGNN, rede viária"]
        D1["<b>Porta</b><br/>deixa passar o que se propaga"]
        D3["<b>Convoluções em grafo</b><br/>ao longo das estradas"]
        D4["<b>Rede recorrente, atenção</b><br/>o resto, em cada sensor"]
        D5["<b>Camada de saída</b><br/>soma 5 rondas destes passos"]
        D1 ==> D3 ==> D4 ==> D5
        D3 ==> D5
    end

    C["<b>Correção</b><br/>das duas previsões"]
    A["<b>V20</b><br/>média das duas previsões"]
    Y["<b>Próxima hora</b><br/>12 previsões por sensor"]

    H -..-> V19
    X ===> V19
    X ===> D2
    R ===> D2
    V4 ==> A
    D5 ==> A
    H -..-> C
    C -.-> A
    A ==> Y

    classDef main fill:#dbeafe,stroke:#2563eb,color:#0b1f44
    classDef optional fill:transparent,stroke:#8b949e,stroke-dasharray:5 4
    class X,R,V1,V2,V3,V4,D1,D3,D4,D5,A,Y main
    class H,C optional
    style V19 fill:transparent,stroke:#2563eb
    style D2 fill:transparent,stroke:#2563eb
```

O [V20](docs/architecture.md#v20-two-networks-in-one-model) é a média de duas redes que erram de maneiras diferentes: o
V19 compara todos os passos e todos os sensores, o [D2STGNN](docs/architecture.md#a-second-model-d2stgnn) segue as
estradas passo a passo. As partes a tracejado vêm com o histórico (`--history-lags 288 2016`). Juntas ajudam no PEMS-BAY e
não no METR-LA, onde a correção, sozinha, ajuda um pouco
([números](docs/architecture.md#v20-two-networks-in-one-model)):

- **Leituras anteriores:** cada token do V19 recebe também uma leitura do dia anterior e uma da semana anterior, à hora
  que se quer prever.
- **Correção:** uma [pequena rede](docs/architecture.md#correction-after-training) ajusta as duas previsões com os
  últimos 14 dias.

No V19, cada token (passo, sensor) junta a leitura, a hora do dia, o dia da semana e uma
representação aprendida de cada sensor. Seguem-se três camadas de atenção temporal e três de
atenção espacial (arquitetura do STAEformer, 1,26 M de parâmetros no METR-LA).

O treino segue o protocolo padrão: divisão cronológica 70/10/20, MAE com máscara sobre as
velocidades originais e janelas de teste iguais às da literatura. Detalhes em
[docs/architecture.md](docs/architecture.md).

## Tabela classificativa

Os melhores modelos publicados em cada conjunto de dados (lugares 1 a 10) e onde ficam o V20 e o V19. MAE de teste em mph (quanto
menor, melhor), por ordem da média dos três erros. Situação em dezembro de 2026.

**METR-LA**

| N.º | Modelo | Entrada | 15 / 30 / 60 min | Média |
|:-:|---|---|:-:|:-:|
| 1 | [Traffic Transformer](https://doi.org/10.1111/tgis.12644) (Transactions in GIS 2020) | 1 hora, 1 dia, 7 dias | 2,43 / 2,79 / 3,28 | 2,83 |
| – | **V20** (este projeto, duas redes) | 1 hora | **2,55 / 2,88 / 3,28** | **2,90** |
| 2 | [AutoSTS](https://doi.org/10.1145/3511808.3557243) (CIKM 2022) | 1 hora | 2,57 / 2,89 / 3,28 | 2,91 |
| 3 | [D2STGNN](https://arxiv.org/abs/2206.09112) (VLDB 2022) | 1 hora | 2,56 / 2,90 / 3,35 | 2,94 |
| 3 | [FUSE-Traffic](https://arxiv.org/abs/2510.16053) (ACM SIGSPATIAL 2025) | 1 hora, relatos de ocorrências | 2,53 / 2,90 / 3,39 | 2,94 |
| 5 | [MLCAFormer](https://doi.org/10.1371/journal.pone.0331139) (PLOS One 2025) | 1 hora | 2,62 / 2,93 / 3,30 | 2,95 |
| 5 | [ST-MambaSync](https://arxiv.org/abs/2404.15899) (Information Fusion 2025) | 1 hora | 2,63 / 2,91 / 3,31 | 2,95 |
| 5 | [TESTAM](https://arxiv.org/abs/2403.02600) (ICLR 2024) | 1 hora | 2,54 / 2,96 / 3,36 | 2,95 |
| 8 | [LHMformer](https://github.com/viciousness-light/LHMformer) (CIKM 2025) | 1 dia | 2,62 / 2,95 / 3,31 | 2,96 |
| 9 | [HimNet](https://arxiv.org/abs/2405.10800) (KDD 2024) | 1 hora | 2,60 / 2,95 / 3,37 | 2,97 |
| – | **V19** (este projeto) | 1 hora | **2,64 / 2,95 / 3,33** | **2,97** |
| 10 | [ST-SSDL](https://arxiv.org/abs/2510.04908) (NeurIPS 2025) | 1 hora, médias semanais | 2,60 / 2,96 / 3,37 | 2,98 |
| 10 | [STEP](https://arxiv.org/abs/2206.09113) (KDD 2022) | 7 dias | 2,61 / 2,96 / 3,37 | 2,98 |

**PEMS-BAY**

| N.º | Modelo | Entrada | 15 / 30 / 60 min | Média |
|:-:|---|---|:-:|:-:|
| – | **V20 com histórico** (este projeto, duas redes) | 14 dias | **1,23 / 1,50 / 1,73** | **1,49** |
| 1 | [kNN-MTS](https://arxiv.org/abs/2505.11625) (IEEE TNNLS 2024) | 7 dias, dados de treino | 1,23 / 1,52 / 1,74 | 1,50 |
| 2 | [LMHR](https://arxiv.org/abs/2505.14737) (IEEE TAI 2025) | 7 dias | 1,25 / 1,53 / 1,75 | 1,51 |
| 2 | [STD-MAE](https://arxiv.org/abs/2312.00516) (IJCAI 2024) | 3 dias | 1,23 / 1,53 / 1,77 | 1,51 |
| – | **V19 com histórico** (este projeto) | 14 dias | **1,27 / 1,53 / 1,75** | **1,52** |
| 4 | [Traffic Transformer](https://doi.org/10.1111/tgis.12644) (Transactions in GIS 2020) | 1 hora, 1 dia, 7 dias | 1,22 / 1,59 / 1,77 | 1,53 |
| 4 | [STEP](https://arxiv.org/abs/2206.09113) (KDD 2022) | 7 dias | 1,26 / 1,55 / 1,79 | 1,53 |
| – | **V20** (este projeto, duas redes) | 1 hora | **1,25 / 1,55 / 1,82** | **1,54** |
| 6 | [AutoSTF](https://arxiv.org/abs/2409.16586) (KDD 2025) | 1 hora | 1,27 / 1,56 / 1,81 | 1,55 |
| 6 | [D2STGNN](https://arxiv.org/abs/2206.09112) (VLDB 2022) | 1 hora | 1,24 / 1,55 / 1,85 | 1,55 |
| 6 | [LHMformer](https://github.com/viciousness-light/LHMformer) (CIKM 2025) | 1 dia | 1,28 / 1,57 / 1,80 | 1,55 |
| 9 | [AutoSTS](https://doi.org/10.1145/3511808.3557243) (CIKM 2022) | 1 hora | 1,28 / 1,57 / 1,83 | 1,56 |
| 9 | [HimNet](https://arxiv.org/abs/2405.10800) (KDD 2024) | 1 hora | 1,27 / 1,57 / 1,84 | 1,56 |
| 9 | [ST-SSDL](https://arxiv.org/abs/2510.04908) (NeurIPS 2025) | 1 hora, médias semanais | 1,26 / 1,57 / 1,86 | 1,56 |
| 9 | [STGM](https://github.com/Mouradost/STGM) (Expert Systems with Applications 2023) | 1 hora | 1,25 / 1,58 / 1,86 | 1,56 |

- **As posições** contam só modelos publicados: revistos por pares, com os valores dos próprios artigos e a mesma regra de
  avaliação. A [tabela completa](docs/leaderboard.md) tem os 24 do METR-LA e os 34 do PEMS-BAY.
- **As nossas linhas não têm posição.** O V20 junta duas redes, enquanto os outros são modelos individuais, e os nossos
  resultados não foram revistos por pares.
- **Outros artigos indicam erros menores do que os do V20,** por exemplo o [ST-Hyper](https://arxiv.org/abs/2509.02217) (CIKM 2025), com
  2,49 / 2,86 / 3,27 no METR-LA. Não têm posição porque não foram revistos por pares, usam outra regra de avaliação ou não se
  podem verificar. A tabela completa [indica todos, com as razões](docs/leaderboard.md#not-ranked).
- **As pequenas diferenças dizem pouco.** Uma ou duas centésimas de mph separam muitos vizinhos. Quando outra equipa volta a
  treinar o mesmo modelo, é frequente o resultado mudar mais do que isso.

## As redes no seu código

Para prever, nada disto é preciso: `model.forecast(table)` trata de tudo. Mas um V20 dá também as suas duas redes como módulos PyTorch comuns,
cada uma com a sua normalização:

```python
import torch
from visu_predict import V20

v19, d2stgnn = V20.from_pretrained("METR-LA").members

speeds = torch.full((1, 12, 207), 60.0)             # (janelas, passos, sensores) em mph; 0 = sem leitura
slot = torch.arange(96, 108)[None]                  # intervalo de cinco minutos do dia: 96 é 08:00
weekday = torch.zeros(1, 12, dtype=torch.long)      # 0 é segunda-feira

with torch.no_grad():
    parts = [m.scaler.inverse_transform(m.network(m.scaler.transform(speeds)[..., None], slot, weekday)) for m in (v19, d2stgnn)]
forecast = sum(parts) / 2                           # (1, 12, 207): a próxima hora. Esta média é o V20
```

Isto é o V20 quando lê a última hora, como no METR-LA. Com histórico (PEMS-BAY, `--history-lags`), o V19 recebe também as leituras do dia e da
semana anteriores, e as duas previsões são corrigidas no fim.

Para integrar as redes noutro projeto, copie [`model.py`](src/visu_predict/model.py) (V19, `STTransformer`) e
[`d2stgnn.py`](src/visu_predict/d2stgnn.py) (`D2STGNN`) para uma mesma pasta de um pacote. Só precisam do PyTorch e do NumPy e têm licença
MIT. Os pesos treinados estão em `v20.pt`, que se abre sem o pacote:

```python
saved = torch.load("v20.pt", map_location="cpu", weights_only=True)     # saved["sensors"]: a ordem dos sensores
for m in saved["members"]:                                              # m["scaler"]: média e desvio-padrão das leituras
    network = build_model(m["model_class"], m["model_config"], adj=saved["adj"].numpy())            # de model.py
    network.load_state_dict(m["weights"])
```

O treino a partir do Python, uma rede de cada vez:

```python
import torch
from visu_predict import STTrainConfig, STTransformer, fit, load_checkpoint, load_st_benchmark

data = load_st_benchmark("data", "METR-LA", batch_size=16, device="cuda")
model = STTransformer(num_nodes=data.num_nodes, steps_per_day=data.steps_per_day)
results = fit(model, data, STTrainConfig(max_epochs=200, precision="bf16"),
              run_dir="runs/metr-la", device="cuda")
print(results["test"]["h12"])          # MAE / RMSE / MAPE a 60 minutos

# mais tarde: reconstruir o modelo treinado e prever um lote
model, scaler, _ = load_checkpoint("runs/metr-la/best.pt", device="cuda")
batch = next(iter(data.test))          # x: (B, 12, N, 1) leituras normalizadas; tod / dow: índices de calendário
with torch.no_grad():
    forecast = scaler.inverse_transform(model(batch["x"], batch["tod"], batch["dow"]))   # (B, 12, N) mph
```

## Comandos

| Comando | O que faz |
|---|---|
| `visu-predict download` | Transfere os ficheiros do METR-LA / PEMS-BAY ([DATA.md](DATA.md)) |
| `visu-predict baselines --dataset D` | Avalia dois métodos simples, para comparação: repetir a última leitura e a média histórica |
| `visu-predict train --dataset D --model v20` | Treina o V20 e mostra as métricas de teste (sem `--model`: só o V19) |
| `visu-predict forecast METR-LA --readings F.csv` | Prevê a próxima hora de cada sensor, com o modelo treinado ou com um V20 seu |
| `visu-predict combine runs/a runs/b` | Faz um V20 a partir de um V19 e de um D2STGNN já treinados |
| `visu-predict evaluate runs/<treino>` | Volta a avaliar um treino e, se pedido, guarda as previsões |
| `visu-predict calibrate runs/<treino>` | Corrige as previsões de um treino com uma pequena rede ajustada aos dados de treino |
| `visu-predict aggregate runs/` | Média ± desvio-padrão de treinos que só diferem na semente |
| `visu-predict ensemble runs/a runs/b ...` | Avalia a média das previsões de vários treinos |
| `visu-predict queue --queue ficheiro.json` | Corre muitos treinos, alguns de cada vez numa GPU, e retoma os interrompidos |
| `visu-predict weather` | Cria ficheiros horários de meteorologia ERA5 para um conjunto de dados |

Todos os comandos têm `--help`. Opções frequentes do `train`:

| Opção | Para quê |
|---|---|
| `--seed 43` | outra semente de treino |
| `--model v20` | treina o [V20](docs/architecture.md#v20-two-networks-in-one-model), as duas redes num só modelo |
| `--history-lags 288 2016` | junta as leituras da mesma hora do dia anterior e da semana anterior (no V20, também a correção) |
| `--weather`, `--holidays` | entradas adicionais só do V19, não do V20 nem do `forecast` |
| `--graph-bias` | informação da rede viária na atenção |
| `--model d2stgnn` | treina o [D2STGNN](docs/architecture.md#a-second-model-d2stgnn), um modelo baseado na rede viária, para combinar com o V19 |
| `--model legacy` | treina o V18 com o mesmo protocolo |
| `--epochs`, `--lr` | alteram a receita de treino |
| `--no-test` | avalia só na validação, para [não tocar no teste](docs/architecture.md#choosing-on-validation-scoring-test-once) enquanto se comparam variantes |

Cada treino escreve em `runs/<nome-do-treino>/`:

| Ficheiro | Conteúdo |
|---|---|
| `results.json` | MAE / RMSE / MAPE de validação e de teste por horizonte, opções de treino, tempos |
| `train_log.txt`, `history.json` | registo por época (gravado a cada época, para poder ser acompanhado no Google Drive) |
| `v20.pt` | com `--model v20`: o modelo completo num só ficheiro. Os dois treinos ficam em `v19/` e `d2stgnn/` |
| `best.pt` | os melhores pesos de uma rede, num ficheiro autossuficiente (inclui a configuração do modelo e a normalização) |
| `last.pt` | estado completo do treino, usado por `--resume` |
| `val_predictions.npz`, `test_predictions.npz` | com `--save-predictions`; necessários para `visu-predict ensemble` |
| `correction.pt`, `correction.json` | escritos por `visu-predict calibrate` |

## Reproduzir os resultados publicados

```bash
visu-predict download
visu-predict queue --queue configs/v19_runs.json --max-concurrent 1   # os 16 treinos
visu-predict aggregate runs/
visu-predict calibrate runs/PEMS-BAY_v19_lags_s* --score test          # V19 + histórico
visu-predict ensemble runs/METR-LA_v19_s*
```

A fila salta os treinos já terminados e retoma os interrompidos, por isso basta voltar a
lançá-la depois de uma quebra de ligação ao Colab. As métricas dos treinos publicados estão em
[`results/`](results).

## Estrutura do projeto

```
src/visu_predict/
├── data.py          # dados do benchmark: janelas, divisão, normalização, calendário, meteorologia
├── model.py         # STTransformer (+ informação da rede viária, transferência para outras redes)
├── d2stgnn.py       # D2STGNN, a segunda rede
├── v20.py           # V20: as duas redes num só modelo
├── hub.py           # os modelos treinados no Hugging Face, pelo nome
├── training.py      # ciclo de treino, paragem antecipada, checkpoints, avaliação, referências
├── metrics.py       # MAE / RMSE / MAPE com máscara, por horizonte
├── benchmark.py     # comandos train / baselines / evaluate
├── calibration.py   # correção das previsões de um modelo treinado
├── analysis.py      # estatísticas entre sementes e ensembles
├── job_queue.py     # fila de treinos
├── weather.py       # criação dos ficheiros ERA5
├── download.py      # transferência dos dados
├── cli.py           # comando `visu-predict`
└── legacy/          # TrafficTransformer V18 (pip install "visu-predict[legacy]")
DATA.md                   # formatos dos ficheiros, grafo da rede viária, dados próprios
configs/                  # v19_runs.json: os treinos por trás de docs/results.md; paper_runs.json: os da 0.2.0
notebooks/                # início rápido e benchmark, para o Colab
results/                  # métricas dos treinos publicados
tools/                    # verificação do treino compilado em treinos já terminados
docs/                     # resultados, arquitetura e estudos
tests/                    # testes pytest (CPU, 1 a 2 min)
```

## Versões

- **`main`**: V20, versão 0.4.0 do pacote ([CHANGELOG](CHANGELOG.md)). O V19 saiu na versão 0.2.0.
- **Etiqueta [`v0.1.0`](https://github.com/almo-intellect/visu-predict/tree/v0.1.0)**: o
  pacote anterior (Transformer codificador-descodificador V14, com pré-codificador GNN
  opcional).
- **Ramos `COLAB_NOBASELINE_V*`**: cópias das pastas de trabalho do Colab. O V19 desses ramos
  é o mesmo modelo do `main`, na organização de ficheiros original.
- **`sota-upgrade`**: extensões experimentais do pacote 0.1.0 (mistura de especialistas,
  Mamba, patching, pré-treino), não avaliadas com este protocolo.

## Desenvolvimento

```bash
git clone https://github.com/almo-intellect/visu-predict && cd visu-predict
pip install -e ".[dev,legacy]"
pytest                 # 1 a 2 min em CPU; VISU_DATA_DIR=<pasta dos dados> acrescenta os testes com dados reais
ruff check src tests tools
```

Ver [CONTRIBUTING.md](CONTRIBUTING.md).

## Licença

MIT, © Almo Intellect. Ver [LICENSE](LICENSE).

## Autores

- Lauro Mota (`lauro.mota@almo.co.mz`), autor principal
