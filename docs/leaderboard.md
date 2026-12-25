# Leaderboard

Published models on METR-LA and PEMS-BAY, the two standard benchmarks for traffic speed forecasting, in order of their test
error, and where the models of this project stand. As of December 2026.

## Rules

- **Same task.** The next hour in steps of five minutes, 70 / 10 / 20 split in time, missing readings left out. The errors at
  15, 30 and 60 minutes are those of steps 3, 6 and 12 alone, over all test windows.
- **Published models.** A position needs a peer-reviewed paper with all three errors. The values come from the model's own
  paper, mostly from its arXiv version, and not from later re-runs. All were compared with their sources on 25 December 2026.
- **Order.** The mean of the three errors (MAE in mph, two decimals, lower is better). Equal means share a position. It is
  not the average over all 12 steps, which many papers do not report.
- **Input** tells how far back a model reads. Days of history help on PEMS-BAY, so compare models with similar input.
- **This project** (bold): means over three trainings, five for V19 on METR-LA. These rows have no position. V20 is two
  networks in one, while the others are single models, and our results are not peer-reviewed.
- **Small differences mean little.** One or two hundredths of a mph separate many neighbours. When another team trains the
  same model again, the result often moves by more.

## METR-LA

21 published models.

| # | Model | Published in | Input | 15 min | 30 min | 60 min | Mean |
|:-:|---|---|---|:-:|:-:|:-:|:-:|
| – | **V20** (this project, two networks) | | 1 hour | **2.55** | **2.88** | **3.28** | **2.90** |
| 1 | [D2STGNN](https://arxiv.org/abs/2206.09112) | VLDB 2022 | 1 hour | 2.56 | 2.90 | 3.35 | 2.94 |
| 1 | [FUSE-Traffic](https://arxiv.org/abs/2510.16053) | ACM SIGSPATIAL 2025 | 1 hour, event reports | 2.53 | 2.90 | 3.39 | 2.94 |
| 3 | [MLCAFormer](https://doi.org/10.1371/journal.pone.0331139) | PLOS One 2025 | 1 hour | 2.62 | 2.93 | 3.30 | 2.95 |
| 3 | [ST-MambaSync](https://arxiv.org/abs/2404.15899) ¹ | Information Fusion 2025 | 1 hour | 2.63 | 2.91 | 3.31 | 2.95 |
| 3 | [TESTAM](https://arxiv.org/abs/2403.02600) | ICLR 2024 | 1 hour | 2.54 | 2.96 | 3.36 | 2.95 |
| 6 | [LHMformer](https://github.com/viciousness-light/LHMformer) | CIKM 2025 | 1 day | 2.62 | 2.95 | 3.31 | 2.96 |
| 7 | [HimNet](https://arxiv.org/abs/2405.10800) | KDD 2024 | 1 hour | 2.60 | 2.95 | 3.37 | 2.97 |
| – | **V19** (this project) | | 1 hour | **2.64** | **2.95** | **3.33** | **2.97** |
| 8 | [ST-SSDL](https://arxiv.org/abs/2510.04908) | NeurIPS 2025 | 1 hour, weekly means | 2.60 | 2.96 | 3.37 | 2.98 |
| 8 | [STEP](https://arxiv.org/abs/2206.09113) | KDD 2022 | 7 days | 2.61 | 2.96 | 3.37 | 2.98 |
| 10 | [STAEformer](https://arxiv.org/abs/2308.10425) | CIKM 2023 | 1 hour | 2.65 | 2.97 | 3.34 | 2.99 |
| 11 | [AutoSTF](https://arxiv.org/abs/2409.16586) | KDD 2025 | 1 hour | 2.65 | 2.99 | 3.35 | 3.00 |
| 11 | [NexuSQN](https://arxiv.org/abs/2307.01482) | IEEE T-ITS 2024 | 1 hour | 2.66 | 2.99 | 3.36 | 3.00 |
| 11 | [STD-MAE](https://arxiv.org/abs/2312.00516) | IJCAI 2024 | 3 days | 2.62 | 2.99 | 3.40 | 3.00 |
| 14 | [DGCRN](https://arxiv.org/abs/2104.14917) | ACM TKDD 2023 | 1 hour | 2.62 | 2.99 | 3.44 | 3.02 |
| 15 | [PM-MemNet](https://arxiv.org/abs/2110.10380) | ICLR 2022 | 1 hour | 2.65 | 3.03 | 3.46 | 3.05 |
| 16 | [Weaver](https://arxiv.org/abs/2511.08888) ¹ | Transportation Research Part C 2026 | 1 hour | 2.72 | 3.04 | 3.41 | 3.06 |
| 17 | [MTGNN](https://arxiv.org/abs/2005.11650) | KDD 2020 | 1 hour | 2.69 | 3.05 | 3.49 | 3.08 |
| 18 | [Graph WaveNet](https://arxiv.org/abs/1906.00121) | IJCAI 2019 | 1 hour | 2.69 | 3.07 | 3.53 | 3.10 |
| 19 | [CIGF](https://www.mdpi.com/2076-3417/16/24/12513) | Applied Sciences 2026 | 1 hour | 2.76 | 3.10 | 3.50 | 3.12 |
| 20 | [DCRNN](https://arxiv.org/abs/1707.01926) | ICLR 2018 | 1 hour | 2.77 | 3.15 | 3.60 | 3.17 |
| 21 | [SIMBAD](https://arxiv.org/abs/2611.09015) | NeurIPS 2026 | 1 hour, 1 day, 14 days | 2.79 | 3.18 | 3.66 | 3.21 |

## PEMS-BAY

30 published models.

| # | Model | Published in | Input | 15 min | 30 min | 60 min | Mean |
|:-:|---|---|---|:-:|:-:|:-:|:-:|
| – | **V20 with history** (this project, two networks) | | 14 days | **1.23** | **1.50** | **1.73** | **1.49** |
| 1 | [kNN-MTS](https://arxiv.org/abs/2505.11625) | IEEE TNNLS 2024 | 7 days, training data | 1.23 | 1.52 | 1.74 | 1.50 |
| 2 | [LMHR](https://arxiv.org/abs/2505.14737) | IEEE TAI 2025 | 7 days | 1.25 | 1.53 | 1.75 | 1.51 |
| 2 | [STD-MAE](https://arxiv.org/abs/2312.00516) | IJCAI 2024 | 3 days | 1.23 | 1.53 | 1.77 | 1.51 |
| – | **V19 with history** (this project) | | 14 days | **1.27** | **1.53** | **1.75** | **1.52** |
| 4 | [STEP](https://arxiv.org/abs/2206.09113) | KDD 2022 | 7 days | 1.26 | 1.55 | 1.79 | 1.53 |
| – | **V20** (this project, two networks) | | 1 hour | **1.25** | **1.55** | **1.82** | **1.54** |
| 5 | [AutoSTF](https://arxiv.org/abs/2409.16586) | KDD 2025 | 1 hour | 1.27 | 1.56 | 1.81 | 1.55 |
| 5 | [D2STGNN](https://arxiv.org/abs/2206.09112) | VLDB 2022 | 1 hour | 1.24 | 1.55 | 1.85 | 1.55 |
| 5 | [LHMformer](https://github.com/viciousness-light/LHMformer) | CIKM 2025 | 1 day | 1.28 | 1.57 | 1.80 | 1.55 |
| 8 | [HimNet](https://arxiv.org/abs/2405.10800) | KDD 2024 | 1 hour | 1.27 | 1.57 | 1.84 | 1.56 |
| 8 | [ST-SSDL](https://arxiv.org/abs/2510.04908) | NeurIPS 2025 | 1 hour, weekly means | 1.26 | 1.57 | 1.86 | 1.56 |
| 8 | [STGM](https://github.com/Mouradost/STGM) | Expert Systems with Applications 2023 | 1 hour | 1.25 | 1.58 | 1.86 | 1.56 |
| 11 | [SIMBAD](https://arxiv.org/abs/2611.09015) | NeurIPS 2026 | 1 hour, 1 day, 14 days | 1.28 | 1.58 | 1.84 | 1.57 |
| 12 | [MLCAFormer](https://doi.org/10.1371/journal.pone.0331139) | PLOS One 2025 | 1 hour | 1.28 | 1.59 | 1.86 | 1.58 |
| 12 | [TESTAM](https://arxiv.org/abs/2403.02600) | ICLR 2024 | 1 hour | 1.29 | 1.59 | 1.85 | 1.58 |
| 12 | [FUSE-Traffic](https://arxiv.org/abs/2510.16053) | ACM SIGSPATIAL 2025 | 1 hour, event reports | 1.27 | 1.59 | 1.88 | 1.58 |
| 12 | [ST-Hyper](https://arxiv.org/abs/2509.02217) | CIKM 2025 | 1 hour | 1.28 | 1.60 | 1.87 | 1.58 |
| 16 | [DGCRN](https://arxiv.org/abs/2104.14917) | ACM TKDD 2023 | 1 hour | 1.28 | 1.59 | 1.89 | 1.59 |
| 16 | [MegaCRN](https://arxiv.org/abs/2211.14701) | AAAI 2023 | 1 hour | 1.28 | 1.60 | 1.88 | 1.59 |
| 16 | [NexuSQN](https://arxiv.org/abs/2307.01482) | IEEE T-ITS 2024 | 1 hour | 1.30 | 1.60 | 1.86 | 1.59 |
| – | **V19** (this project) | | 1 hour | **1.30** | **1.60** | **1.87** | **1.59** |
| 16 | [Weaver](https://arxiv.org/abs/2511.08888) ¹ | Transportation Research Part C 2026 | 1 hour | 1.32 | 1.61 | 1.85 | 1.59 |
| 20 | [ST-MambaSync](https://arxiv.org/abs/2404.15899) ¹ | Information Fusion 2025 | 1 hour | 1.30 | 1.63 | 1.87 | 1.60 |
| 20 | [DFDGCN](https://arxiv.org/abs/2312.11933) | ICASSP 2024 | 1 hour | 1.30 | 1.61 | 1.90 | 1.60 |
| 20 | [STAEformer](https://arxiv.org/abs/2308.10425) | CIKM 2023 | 1 hour | 1.31 | 1.62 | 1.88 | 1.60 |
| 20 | [STID](https://arxiv.org/abs/2208.05233) | CIKM 2022 | 1 hour | 1.30 | 1.62 | 1.89 | 1.60 |
| 24 | [PM-MemNet](https://arxiv.org/abs/2110.10380) | ICLR 2022 | 1 hour | 1.27 | 1.62 | 1.95 | 1.61 |
| 24 | [ST-MLP](https://arxiv.org/abs/2308.07496) ¹ | IEEE T-ITS 2026 | 1 hour | 1.32 | 1.62 | 1.90 | 1.61 |
| 26 | [HIEST](https://arxiv.org/abs/2309.11284) | CIKM 2023 | 1 hour | 1.30 | 1.63 | 1.93 | 1.62 |
| 26 | [GTS](https://arxiv.org/abs/2101.06861) ² | ICLR 2021 | 1 hour | 1.32 | 1.64 | 1.91 | 1.62 |
| 28 | [Graph WaveNet](https://arxiv.org/abs/1906.00121) | IJCAI 2019 | 1 hour | 1.30 | 1.63 | 1.95 | 1.63 |
| 29 | [MTGNN](https://arxiv.org/abs/2005.11650) | KDD 2020 | 1 hour | 1.32 | 1.65 | 1.94 | 1.64 |
| 30 | [DCRNN](https://arxiv.org/abs/1707.01926) | ICLR 2018 | 1 hour | 1.38 | 1.74 | 2.07 | 1.73 |

¹ From the arXiv version. The journal version, which we could not read, may differ: ST-MambaSync and ST-MLP appeared under
another title, and an erratum to Weaver was published in December 2026.<br>
² From the corrected table of the paper.

## Not ranked

### Reviewed, but scored in another way or not possible to check

On PEMS-BAY hardly any readings are missing, so the rule for missing readings makes no difference there. That is why some of
these models have a position on PEMS-BAY only.

| Model | Dataset | 15&nbsp;/&nbsp;30&nbsp;/&nbsp;60&nbsp;min | Why it has no position |
|---|---|:-:|---|
| [ST-Hyper](https://arxiv.org/abs/2509.02217) (CIKM 2025) | METR&#8209;LA | 2.49&nbsp;/&nbsp;2.86&nbsp;/&nbsp;3.27 | Unusually low on METR-LA but not on PEMS-BAY, as with MegaCRN. The scoring cannot be checked: the code folder of the paper holds nothing but a one-line README |
| [HIEST](https://arxiv.org/abs/2309.11284) (CIKM 2023) | METR&#8209;LA | 2.46&nbsp;/&nbsp;2.89&nbsp;/&nbsp;3.37 | All METR-LA errors in the paper are lower than elsewhere: MTGNN has 2.49 / 2.91 / 3.38 there and 2.69 / 3.05 / 3.49 in its own paper. The reason is not known |
| [MegaCRN](https://arxiv.org/abs/2211.14701) (AAAI 2023) | METR&#8209;LA | 2.52&nbsp;/&nbsp;2.93&nbsp;/&nbsp;3.38 | The code counts batches without a valid reading as free of error. Re-runs with the usual rule give 2.62 to 2.65 / 3.01 to 3.04 / 3.48 to 3.51 |
| SAGDFN (ICDE 2024) | METR&#8209;LA | 2.56&nbsp;/&nbsp;2.94&nbsp;/&nbsp;3.37 | Same rule as MegaCRN |
| [GTS](https://arxiv.org/abs/2101.06861) (ICLR 2021) | METR&#8209;LA | 2.64&nbsp;/&nbsp;3.01&nbsp;/&nbsp;3.41 | Same rule as MegaCRN. The usual rule gives about 2.75 / 3.13 / 3.55 |
| [STGM](https://github.com/Mouradost/STGM) (Expert Systems with Applications 2023) | METR&#8209;LA | 2.57&nbsp;/&nbsp;2.86&nbsp;/&nbsp;3.23 | The public code counts missing readings as free of error. Whether this holds for the paper's table is not confirmed |
| LSTTN (Knowledge-Based Systems 2024) | METR&#8209;LA<br>PEMS&#8209;BAY | 2.42&nbsp;/&nbsp;2.65&nbsp;/&nbsp;2.96<br>1.06&nbsp;/&nbsp;1.26&nbsp;/&nbsp;1.48 | Each error seems to be the mean over all steps up to that time. This follows from the values given for other models |
| COOL (Information Fusion 2024) | METR&#8209;LA<br>PEMS&#8209;BAY | 2.57&nbsp;/&nbsp;3.01&nbsp;/&nbsp;3.43<br>1.13&nbsp;/&nbsp;1.53&nbsp;/&nbsp;1.84 | The values look shifted by one step. This follows from the numbers, not from code |

How much the rule matters: at 15 minutes, the same V19 forecasts for METR-LA score between 2.32 and 2.64 mph, depending on
the rule ([table](research/2026-12-v19-vs-sota/README.md#5-published-numbers-that-cannot-be-compared-with-ours)).

### No peer-reviewed version found

- **TITAN, GAMMA-Net, T-Graphormer, ST-GFM, NSTformer and STEI-PCN** report lower errors than the ranked models, for example
  2.41 / 2.72 / 3.08 (TITAN on METR-LA). Their code, logs or tables point to another scoring rule: means over all steps up to
  each horizon, or missing readings that count as free of error.
- **ST-Sheaf** scores like MegaCRN, and **STGAtt** uses only part of PEMS-BAY.
- **Others:** CompFormer, DSTCGCN, LESTformer, PH-FC-Att, SHR, STKAN, ST-Mamba, Strada-LLM, TAEGCN, and Chronos-2 without
  training on the data.

### Not enough data

- **Own table not seen,** only values quoted by others, which partly contradict each other: AdpSTGCN, RGDAN, TASSGN and
  Trafformer.
- **Not all three horizons:** AdaST, GC-MoE, M2Net, STOT, TESTAM+ and UniST-Pred.

## Sources

All 212 collected results, also re-runs by other teams, with RMSE, MAPE, sources and remarks:
[leaderboard.json](research/2026-12-v19-vs-sota/data/leaderboard.json). How they were collected and checked:
[research of December 2026](research/2026-12-v19-vs-sota/README.md).

Is a result missing or wrong? Please [open an issue](https://github.com/almo-intellect/visu-predict/issues) with a link to the
paper.
