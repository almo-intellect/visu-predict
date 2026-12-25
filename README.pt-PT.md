# VISU Predict

[English](README.md) · **Português (Portugal)**

[![CI](https://github.com/almo-intellect/visu-predict/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/almo-intellect/visu-predict/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![Licença: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/almo-intellect/visu-predict/blob/main/notebooks/benchmark_colab.ipynb)
[![Modelos no Hugging Face](https://img.shields.io/badge/Hugging%20Face-modelos-FFD21E?logo=huggingface)](https://huggingface.co/almointellect/visu-predict)
[![Demonstração no Hugging Face](https://img.shields.io/badge/Hugging%20Face-demo-FFD21E?logo=huggingface)](https://huggingface.co/spaces/almointellect/visu-predict-demo)

**Previsão de tráfego para redes de sensores rodoviários.** O VISU Predict lê a última hora
de leituras de cada sensor (12 passos de 5 minutos) e prevê a hora seguinte para todos ao
mesmo tempo. O modelo é o V20: duas redes que funcionam como uma só, um Transformer
espácio-temporal (V19) e uma rede que segue o grafo da rede viária (D2STGNN).

O repositório inclui:

- **Um comando** para treinar o V20, outro para o avaliar e outro para prever com ele.
- **O protocolo padrão do METR-LA / PEMS-BAY**, para que os resultados se comparem
  diretamente com os publicados.
- **As ferramentas para os reproduzir:** transferência dos dados, receitas de treino,
  estatísticas entre sementes e ensembles.

**No Hugging Face:** o [V20 pronto a usar](https://huggingface.co/almointellect/visu-predict), com os treinos do V19 e do D2STGNN
que deram os resultados abaixo, e uma [demonstração](https://huggingface.co/spaces/almointellect/visu-predict-demo) no browser, com um dia
de tráfego em Los Angeles.

## Como funciona

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "rankSpacing": 32, "nodeSpacing": 40, "subGraphTitleMargin": {"top": 0, "bottom": 10}}}}%%
flowchart TB
    accTitle: Arquitetura do VISU Predict
    accDescr: As leituras da última hora entram em duas redes, o V19 e o D2STGNN, que segue também a rede viária. O V20 é a média das suas previsões para a hora seguinte. As leituras anteriores e uma correção com os últimos 14 dias são opcionais.

    H["<b>Leituras anteriores</b><br/>até 14 dias atrás"]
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
        D1["<b>Porta</b><br/>passa o que se propaga"]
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
atenção espacial (desenho do STAEformer, 1,26 M de parâmetros no METR-LA).

O treino segue o protocolo padrão: divisão cronológica 70/10/20, MAE com máscara sobre as
velocidades originais e janelas de teste iguais às da literatura. Detalhes em
[docs/architecture.md](docs/architecture.md) (em inglês).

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
- **Face à literatura:** na média dos três erros, o V20 fica à frente de 23 dos 24 modelos individuais revistos por pares
  e comparáveis no METR-LA, onde o Traffic Transformer (2020) tem um valor menor, e com histórico à frente de todos os 34
  no PEMS-BAY. Como é a média de duas redes, não conta numa classificação de modelos individuais. Nessa, o V19 sozinho
  partilha o 9.º lugar no METR-LA.
- **Sem histórico,** a média de dois treinos do D2STGNN tem um erro médio
  [igual ou inferior](docs/results.md#which-models-to-average) ao do par do V20.
- **Treinado de novo em dezembro de 2026.** Para o V19, a versão 0.2.0 indicava 2,70 / 3,01 / 3,38 e
  1,35 / 1,65 / 1,90, porque o `--compile` tinha
  [estragado o treino](docs/architecture.md#training-with---compile).

As tabelas completas (RMSE, MAPE, dispersão entre sementes), a comparação com os modelos
publicados, a classificação e as ablações estão em **[docs/results.md](docs/results.md)** (em inglês). A
comparação do V19 com o estado da arte, e o que se tentou para o melhorar, está no
[estudo de dezembro de 2026](docs/research/2026-12-v19-vs-sota/README.md) (em inglês).

## Tabela classificativa

Os melhores modelos publicados em cada conjunto de dados (lugares 1 a 10), e o lugar do V20 e do V19 entre eles. MAE de teste em mph (quanto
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
  avaliação. A [tabela completa](docs/leaderboard.md) (em inglês) tem os 24 do METR-LA e os 34 do PEMS-BAY.
- **As nossas linhas não têm posição.** O V20 junta duas redes, enquanto os outros são modelos individuais, e os nossos
  resultados não foram revistos por pares.
- **Outros artigos indicam erros menores do que os do V20,** por exemplo o [ST-Hyper](https://arxiv.org/abs/2509.02217) (CIKM 2025), com
  2,49 / 2,86 / 3,27 no METR-LA. Não têm posição porque não foram revistos por pares, usam outra regra de avaliação ou não se
  podem verificar. A tabela completa [indica todos, com as razões](docs/leaderboard.md#not-ranked).
- **As pequenas diferenças dizem pouco.** Uma ou duas centésimas de mph separam muitos vizinhos. Quando outra equipa volta a
  treinar o mesmo modelo, o resultado varia muitas vezes mais do que isso.

## Início rápido

```bash
pip install "visu-predict @ git+https://github.com/almo-intellect/visu-predict"

visu-predict download                                 # METR-LA + PEMS-BAY (160 MB) para ./data
visu-predict train --dataset METR-LA --model v20      # treina e testa o V20; tudo em ./runs/<nome-do-treino>/
visu-predict forecast runs/<nome-do-treino> --readings data/METR-LA.csv --out proxima_hora.csv
```

O último comando prevê a hora que se segue à última linha de uma tabela de leituras; com `--at "2012-06-20 17:00"`, parte
de uma hora anterior. No PEMS-BAY, treine com `--history-lags 288 2016`. Sem `--model v20`, o `train` treina só o V19.

- **GPU.** O treino usa a GPU automaticamente. Se for preciso, instale primeiro uma versão
  do PyTorch com CUDA (ver [pytorch.org](https://pytorch.org/get-started/locally/)). Numa
  A100 ou L4, acrescente `--precision bf16` para treinar mais depressa. Evite `--compile` por
  agora: com algumas versões do PyTorch, [estraga o treino](docs/architecture.md#training-with---compile).
- **CPU.** Chega para os testes e para experimentar, mas um treino completo precisa de GPU
  (o V19 entre uma e algumas horas, o V20 cerca do dobro).
- **Sem GPU local?** Use o [notebook do Colab](notebooks/benchmark_colab.ipynb).

Cada treino escreve em `runs/<nome-do-treino>/`:

| Ficheiro | Conteúdo |
|---|---|
| `results.json` | MAE / RMSE / MAPE de validação e de teste por horizonte, opções de treino, tempos |
| `train_log.txt`, `history.json` | registo por época (gravado a cada época, para poder ser acompanhado no Google Drive) |
| `v20.pt` | com `--model v20`: o modelo completo num só ficheiro. Os dois treinos ficam em `v19/` e `d2stgnn/` |
| `best.pt` | melhores pesos de uma rede, autossuficiente (inclui a configuração do modelo e a normalização) |
| `last.pt` | estado completo do treino, usado por `--resume` |
| `val_predictions.npz`, `test_predictions.npz` | com `--save-predictions`; necessários para `visu-predict ensemble` |
| `correction.pt`, `correction.json` | escritos por `visu-predict calibrate` |

## Comandos

| Comando | O que faz |
|---|---|
| `visu-predict download` | Transfere os ficheiros do METR-LA / PEMS-BAY ([DATA.md](DATA.md)) |
| `visu-predict baselines --dataset D` | Avalia as referências ingénuas (repetir a última leitura, média histórica) |
| `visu-predict train --dataset D --model v20` | Treina o V20 e mostra as métricas de teste (sem `--model`: só o V19) |
| `visu-predict forecast runs/<treino> --readings F.csv` | Prevê com um V20 a próxima hora de cada sensor |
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
| `--weather`, `--holidays` | entradas adicionais |
| `--graph-bias` | informação da rede viária na atenção |
| `--model d2stgnn` | treina o [D2STGNN](docs/architecture.md#a-second-model-d2stgnn), um modelo baseado na rede viária, para combinar com o V19 |
| `--model legacy` | treina o V18 com o mesmo protocolo |
| `--epochs`, `--lr` | altera a receita de treino |
| `--no-test` | avalia só na validação, para [não tocar no teste](docs/architecture.md#choosing-on-validation-scoring-test-once) enquanto se comparam variantes |

## Os seus próprios dados

Ponha `MINHACIDADE.csv` (primeira coluna: datas e horas; depois uma coluna por sensor) em
`data/` e corra:

```bash
visu-predict baselines --dataset MINHACIDADE
visu-predict train --dataset MINHACIDADE --model v20      # ou sem --model v20, se não houver grafo da rede viária
```

As leituras iguais a `0` contam como em falta. O V20 precisa do grafo da rede viária, na forma de uma matriz de
adjacência (`adj_MINHACIDADE.pkl` / `.npy`); o V19 sozinho não. Para juntar
meteorologia, indique a localização da rede:
`visu-predict weather --datasets MINHACIDADE --lat -25.97 --lon 32.57 --tz Africa/Maputo`.

Com poucas semanas de leituras, compensa partir de um modelo de uma rede grande: num
[ensaio com a Cidade do Cabo](docs/results.md#in-another-city-cape-town-and-maputo), o erro baixou
15% com uma semana e 4% com duas. Os passos estão em
[transferência para outra rede](docs/architecture.md#transfer-to-another-network). Os
formatos dos ficheiros estão em [DATA.md](DATA.md).

## API em Python

```python
import pandas as pd
from visu_predict import V20

model = V20.load("runs/<nome-do-treino>", device="cuda")                 # ou o caminho de um v20.pt
readings = pd.read_csv("leituras.csv", index_col=0, parse_dates=True)    # uma linha por 5 minutos, uma coluna por sensor
table = model.forecast(readings)                                         # os próximos 12 passos, na mesma forma
```

Basta uma hora de leituras; com histórico, são precisos os últimos 15 dias. As redes também podem ser treinadas e
usadas uma a uma:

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

## Reproduzir os resultados publicados

```bash
visu-predict download
visu-predict queue --queue configs/v19_runs.json --max-concurrent 1   # os 16 treinos
visu-predict aggregate runs/
visu-predict calibrate runs/PEMS-BAY_v19_lags_s* --score test          # V19 + histórico
visu-predict ensemble runs/METR-LA_v19_s*
```

A fila salta os treinos já terminados e retoma os interrompidos, por isso basta voltar a
lançá-la depois de uma desconexão do Colab. As métricas dos treinos publicados estão em
[`results/`](results).

## Estrutura do projeto

```
src/visu_predict/
├── data.py          # dados do benchmark: janelas, divisão, normalização, calendário, meteorologia
├── model.py         # STTransformer (+ informação da rede viária, transferência para outras redes)
├── d2stgnn.py       # D2STGNN, a segunda rede
├── v20.py           # V20: as duas redes num só modelo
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
configs/                  # v19_runs.json: os treinos por trás de docs/results.md; paper_runs.json: os da 0.2.0
notebooks/                # notebook do Colab
results/                  # métricas dos treinos publicados
tools/                    # verificação do treino compilado em treinos já terminados
docs/                     # resultados, arquitetura e estudos
tests/                    # testes pytest (CPU, 1 a 2 min)
```

## Versões

- **`main`**: V20, versão 0.3.1 do pacote ([CHANGELOG](CHANGELOG.md)). O V19 saiu na versão 0.2.0.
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
