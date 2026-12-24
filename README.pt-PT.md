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
mesmo tempo. Usa um Transformer espácio-temporal ao nível do sensor, a versão V19 do modelo
de tráfego VISU.

O repositório inclui:

- **O protocolo padrão do METR-LA / PEMS-BAY**, para que os resultados se comparem
  diretamente com os publicados.
- **As ferramentas para os reproduzir:** transferência dos dados, receitas de treino,
  estatísticas entre sementes e ensembles.

**No Hugging Face:** os [modelos V19 e D2STGNN treinados](https://huggingface.co/almointellect/visu-predict) que deram os resultados
abaixo, e uma [demonstração](https://huggingface.co/spaces/almointellect/visu-predict-demo) no browser, com um dia
de tráfego em Los Angeles.

## Como funciona

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "rankSpacing": 32, "nodeSpacing": 40, "subGraphTitleMargin": {"top": 0, "bottom": 10}}}}%%
flowchart TB
    accTitle: Arquitetura do VISU Predict
    accDescr: As leituras da última hora entram no V19, que prevê a hora seguinte. As leituras anteriores, um segundo modelo baseado na rede viária, uma correção e a média das duas previsões são opcionais.

    H["<b>Leituras anteriores</b><br/>ontem, semana anterior"]
    X["<b>Última hora</b><br/>12 leituras por sensor,<br/>hora, dia da semana"]
    R["<b>Rede viária</b><br/>ligações entre sensores"]

    subgraph V19["V19, o modelo principal"]
        V1["<b>Um token por leitura</b><br/>com hora, dia e sensor"]
        V2["<b>Atenção temporal</b><br/>3 camadas, em cada sensor"]
        V3["<b>Atenção espacial</b><br/>3 camadas, em cada passo"]
        V4["<b>Camada de saída</b><br/>12 passos por sensor"]
        V1 ==> V2 ==> V3 ==> V4
    end

    subgraph D2["D2STGNN, um segundo modelo"]
        D1["<b>Porta</b><br/>passa o que se propaga"]
        D3["<b>Convoluções em grafo</b><br/>ao longo das estradas"]
        D4["<b>Rede recorrente, atenção</b><br/>o resto, em cada sensor"]
        D5["<b>Camada de saída</b><br/>soma 5 rondas destes passos"]
        D1 -.-> D3 -.-> D4 -.-> D5
        D3 -.-> D5
    end

    C["<b>Correção</b><br/>com os últimos 14 dias"]
    A["<b>Média</b><br/>das duas previsões"]
    Y["<b>Próxima hora</b><br/>12 previsões por sensor"]

    H -..-> V19
    X ===> V19
    X -..-> D2
    R -..-> D2
    V4 ==> Y
    V4 -.-> C
    D5 -.-> C
    C -.-> A -.-> Y

    classDef main fill:#dbeafe,stroke:#2563eb,color:#0b1f44
    classDef optional fill:transparent,stroke:#8b949e,stroke-dasharray:5 4
    class X,V1,V2,V3,V4,Y main
    class H,R,D1,D3,D4,D5,C,A optional
    style V19 fill:transparent,stroke:#2563eb
    style D2 fill:transparent,stroke:#8b949e,stroke-dasharray:5 4
```

A azul está o caminho normal, da última hora para a próxima. As partes a tracejado são opcionais:

- **Leituras anteriores** (`train --history-lags 288 2016`): cada token recebe também uma leitura do dia anterior e
  uma da semana anterior, à hora que se quer prever.
- **D2STGNN** (`train --model d2stgnn`): uma [segunda rede](docs/architecture.md#a-second-model-d2stgnn), que
  segue o grafo da rede viária.
- **Correção** (`calibrate --history on`): uma [pequena rede](docs/architecture.md#correction-after-training)
  usa os últimos 14 dias para ajustar as previsões de um modelo já treinado.
- **Média** (`ensemble`, ou `ensemble --corrected` depois de uma correção): a média das duas previsões.

No V19, cada token (passo, sensor) junta a leitura, a hora do dia, o dia da semana e uma
representação aprendida de cada sensor. Seguem-se três camadas de atenção temporal e três de
atenção espacial (desenho do STAEformer, 1,26 M de parâmetros no METR-LA).

O treino segue o protocolo padrão: divisão cronológica 70/10/20, MAE com máscara sobre as
velocidades originais e janelas de teste iguais às da literatura. Detalhes em
[docs/architecture.md](docs/architecture.md) (em inglês).

## Resultados em resumo

MAE de teste em mph a 15 / 30 / 60 minutos (quanto menor, melhor). As linhas V19 são médias de
treinos com sementes (seeds) diferentes: cinco no METR-LA, três no PEMS-BAY. As combinações com o
D2STGNN são médias de três pares de modelos.

| Modelo | METR-LA | PEMS-BAY |
|---|---|---|
| **V19** | **2,64 / 2,95 / 3,33** | **1,30 / 1,60 / 1,87** |
| **V19 + histórico** (ontem, semana anterior, últimos 14 dias) | | **1,27 / 1,53 / 1,75** |
| V19, média das previsões das suas sementes | 2,61 / 2,91 / 3,27 | 1,29 / 1,58 / 1,84 |
| **V19 + D2STGNN**, média das previsões dos 2 modelos | **2,55 / 2,88 / 3,28** | **1,25 / 1,55 / 1,82** |
| **V19 + D2STGNN, ambos com histórico**, média das previsões dos 2 modelos | | **1,23 / 1,50 / 1,73** |
| D2STGNN (VLDB 2022) | 2,56 / 2,90 / 3,35 | 1,24 / 1,55 / 1,85 |
| STAEformer (CIKM 2023) | 2,65 / 2,97 / 3,34 | 1,31 / 1,62 / 1,88 |
| Graph WaveNet (IJCAI 2019) | 2,69 / 3,07 / 3,53 | 1,30 / 1,63 / 1,95 |
| DCRNN (ICLR 2018) | 2,77 / 3,15 / 3,60 | 1,38 / 1,74 / 2,07 |
| V18 (modelo VISU anterior) | 3,64 / 3,79 / 4,11 | 2,15 / 2,24 / 2,39 |
| Repetir a última leitura | 4,02 / 5,09 / 6,80 | 1,59 / 2,17 / 3,04 |

- **Face ao V18:** o erro médio desce 23% no METR-LA e 32% no PEMS-BAY, com cerca de metade
  dos parâmetros.
- **Face à literatura:** entre os melhores modelos revistos por pares a 60 minutos no METR-LA, e cerca de
  0,1 mph atrás dos melhores a 15 minutos. Com histórico no PEMS-BAY, é segundo a 30 e a 60 minutos.
- **Com um segundo modelo:** o pacote também treina o [D2STGNN](docs/architecture.md#a-second-model-d2stgnn), que se
  baseia no grafo da rede viária. No METR-LA, e com histórico no PEMS-BAY, a média das suas previsões com as de um
  V19 tem erros menores a 30 e a 60 minutos do que qualquer modelo individual revisto por pares e comparável, e está
  ao nível dos melhores a 15. Sem histórico, o D2STGNN é em média o mais preciso dos dois, e
  [a média de dois treinos do D2STGNN](docs/results.md#which-models-to-average) tem um erro médio igual ou inferior ao
  desta combinação.
- **Treinado de novo em dezembro de 2026.** A versão 0.2.0 indicava 2,70 / 3,01 / 3,38 e
  1,35 / 1,65 / 1,90, porque o `--compile` tinha
  [estragado o treino](docs/architecture.md#training-with---compile).

As tabelas completas (RMSE, MAPE, dispersão entre sementes), a comparação com os modelos
publicados, a classificação e as ablações estão em **[docs/results.md](docs/results.md)** (em inglês). A
comparação do V19 com o estado da arte, e o que se tentou para o melhorar, está no
[estudo de dezembro de 2026](docs/research/2026-12-v19-vs-sota/README.md) (em inglês).

## Início rápido

```bash
pip install "visu-predict @ git+https://github.com/almo-intellect/visu-predict"

visu-predict download                       # METR-LA + PEMS-BAY (160 MB) para ./data
visu-predict baselines --dataset METR-LA    # verificação: repetir a última leitura dá MAE médio 5,14
visu-predict train --dataset METR-LA        # treina e testa o V19; resultados em ./runs/<nome-do-treino>/
```

- **GPU.** O treino usa a GPU automaticamente. Se for preciso, instale primeiro uma versão
  do PyTorch com CUDA (ver [pytorch.org](https://pytorch.org/get-started/locally/)). Numa
  A100 ou L4, acrescente `--precision bf16` para treinar mais depressa. Evite `--compile` por
  agora: com algumas versões do PyTorch, [estraga o treino](docs/architecture.md#training-with---compile).
- **CPU.** Chega para os testes e para experimentar, mas um treino completo precisa de GPU
  (entre uma e algumas horas).
- **Sem GPU local?** Use o [notebook do Colab](notebooks/benchmark_colab.ipynb).

Cada treino escreve em `runs/<nome-do-treino>/`:

| Ficheiro | Conteúdo |
|---|---|
| `results.json` | MAE / RMSE / MAPE de validação e de teste por horizonte, opções de treino, tempos |
| `train_log.txt`, `history.json` | registo por época (gravado a cada época, para poder ser acompanhado no Google Drive) |
| `best.pt` | melhores pesos, autossuficiente (inclui a configuração do modelo e a normalização) |
| `last.pt` | estado completo do treino, usado por `--resume` |
| `val_predictions.npz`, `test_predictions.npz` | com `--save-predictions`; necessários para `visu-predict ensemble` |
| `correction.pt`, `correction.json` | escritos por `visu-predict calibrate` |

## Comandos

| Comando | O que faz |
|---|---|
| `visu-predict download` | Transfere os ficheiros do METR-LA / PEMS-BAY ([DATA.md](DATA.md)) |
| `visu-predict baselines --dataset D` | Avalia as referências ingénuas (repetir a última leitura, média histórica) |
| `visu-predict train --dataset D` | Treina com paragem antecipada e mostra as métricas de teste |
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
| `--history-lags 288 2016` | junta as leituras da mesma hora do dia anterior e da semana anterior |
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
visu-predict train --dataset MINHACIDADE
```

As leituras iguais a `0` contam como em falta. A matriz de adjacência
(`adj_MINHACIDADE.pkl` / `.npy`) só é necessária para `--graph-bias` e `--model d2stgnn`. Para juntar
meteorologia, indique a localização da rede:
`visu-predict weather --datasets MINHACIDADE --lat -25.97 --lon 32.57 --tz Africa/Maputo`.

Com poucas semanas de leituras, compensa partir de um modelo de uma rede grande: num
[ensaio com a Cidade do Cabo](docs/results.md#in-another-city-cape-town-and-maputo), o erro baixou
15% com uma semana e 4% com duas. Os passos estão em
[transferência para outra rede](docs/architecture.md#transfer-to-another-network). Os
formatos dos ficheiros estão em [DATA.md](DATA.md).

## API em Python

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
├── d2stgnn.py       # D2STGNN, o segundo modelo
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

- **`main`**: V19, versão 0.2.0 do pacote ([CHANGELOG](CHANGELOG.md)).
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
