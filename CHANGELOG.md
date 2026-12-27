# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.4.0] - 2026-12-27

The best model by name, and front pages that start with using it.

### Added
- **The trained models by name.** `V20.from_pretrained("METR-LA")` and `visu-predict forecast METR-LA --readings F.csv` fetch the best
  model from [Hugging Face](https://huggingface.co/almointellect/visu-predict) and keep it; `evaluate METR-LA` scores it. Also for
  PEMS-BAY. The package `huggingface_hub` is now installed along.
- **[Quick start for Colab](notebooks/quickstart_colab.ipynb):** the trained model, a forecast and what happened, in two minutes and
  without a GPU.
- **For your own sensors:** how to make the table of readings and the road graph ([DATA.md](DATA.md#making-the-table-of-readings)), how to forecast
  every five minutes in a service, and how to forecast with V19 alone or with a model moved to another city.
- **[Measurements inside the networks](docs/research/2026-12-v19-vs-sota/inside/README.md)** on METR-LA: which sensors move a forecast,
  which parts of V19 matter, and how alike two trainings are. With maps, logs and scripts.
- The errors of the averages of two networks for every pair of trainings
  ([pairs_of_two.json](docs/research/2026-12-v19-vs-sota/data/pairs_of_two.json)).
- **[V20 by day, by traffic state and from the
  inside](docs/research/2026-12-v19-vs-sota/experiments.md#stage-j-25-december-2026-v20-by-day-by-traffic-state-and-from-the-inside).**
  The gain of V20 over each of its networks, now with intervals over days and trainings: it holds on the test period in all four
  settings. Where it arises, what D2STGNN relies on, and the same look inside the networks for PEMS-BAY. Days of history do not
  help on METR-LA as input. The plan was published before the runs. [Data and
  scripts](docs/research/2026-12-v19-vs-sota/stage_j/README.md).

### Changed
- **The front page starts with using the model** and training it on another road network; results and architecture follow.
- **On Hugging Face,** the two models to use are now `METR-LA/v20.pt` and `PEMS-BAY/v20.pt`, and all trainings lie in `runs/`. The former
  layout is kept there as revision `v0.3.1`.

### Fixed
- **Empty cells in a training file** count as missing readings, like 0. One of them used to spoil the whole training without a message.
- **Leaderboard.** Reviewed models were missing: Traffic Transformer (2020) and AutoSTS (2022) are now 1st and 2nd on METR-LA,
  and FC-GAGA and GMAN are ranked, too. So V20 is ahead of 23 of 24 single models on METR-LA in the mean of the three errors, not
  of all, and with history ahead of all 34 on PEMS-BAY. Eight more models are listed without a position, with the reason.
- The reasons for leaving out ST-Hyper, HIEST, LSTTN and COOL say only what could be checked.
- Three values in [experiments.md](docs/research/2026-12-v19-vs-sota/experiments.md) were off by 0.001 because they had been
  rounded twice. Two of them were also in the overview of the research.

## [0.3.1] - 2026-12-25

Rounded forecasts print as rounded, and there is a leaderboard. Trained models and their forecasts stay the same.

### Added
- **Leaderboard** of the published models on METR-LA (21) and PEMS-BAY (30), and where V20 and V19 stand:
  [docs/leaderboard.md](docs/leaderboard.md). The ten best of each are on the front page.

### Fixed
- `V20.forecast` returns 64-bit numbers, so a table rounded with `round(1)` shows 62.6 and no longer 62.599998. The
  forecasts themselves are the same.
- ST-MambaSync, LMHR and ST-MLP had been collected as preprints, although they were already published in journals. The
  ranking in [docs/results.md](docs/results.md#ranking-december-2026) counts them now. On METR-LA, V19 is 7th, 4th and 3rd at
  15, 30 and 60 minutes, instead of 6th, 3rd and 2nd. On PEMS-BAY, V19 with history is 8th at 15 minutes, instead of 7th.

## [0.3.0] - 2026-12-24 - V20

**V20 joins V19 and D2STGNN in one model.** Average test MAE 2.850 on METR-LA (V19 alone 2.925), 1.493 on PEMS-BAY (1.542)
and 1.440 there with history (1.469). `train` without `--model v20` still trains V19, and all new options are off by default.

### Added
- **`train --model v20`**: one command trains both networks, fits their corrections with history if `--history-lags` is given,
  joins them in one file, `v20.pt`, and scores the result.
- **`forecast`**: the next hour of every sensor from a CSV of readings. In Python: `V20.load(...).forecast(table)`.
- **`combine`** makes a V20 from runs that are trained already. `evaluate` and `aggregate` work with V20 runs, too.
- Validation-only scoring, so the test split stays unseen while variants are compared:
  `train --no-test`, `evaluate --split val` and `aggregate --split val`. `results.json` now
  also holds the validation metrics (`val`, `val_per_step`), and `--save-predictions` also
  writes `val_predictions.npz`.
- `evaluate --record` adds the metrics of a split to `results.json` for `aggregate`, for example
  the test metrics of a run trained with `--no-test`. Such a run is scored on the test split only
  with an explicit `--split test`.
- `--scaler observed`: input mean and standard deviation without the zero (missing) readings.
- `--holdout-days`: keeps the last days of training windows out of training and returns them
  as `data.holdout`.
- `--curriculum-batches`: the loss starts with the first forecast step and takes in one more
  step every N batches (`loss_steps` in `history.json`).
- `--health-windows`: share of training readings above the forecast after every epoch
  (`train_above`), and the typical miss per speed band at the end (`bias` in `results.json`,
  from `metrics.bias_profile`). The log shows the largest one above 40 mph next to its limit.
- `results.json` records the package, PyTorch, CUDA and Python versions, the GPU and the
  source commit (`environment`). The commit comes from the variable `VISU_COMMIT` or from git.
- `WindowBatcher.at()`: a batcher over chosen windows of the same data.
- `visu-predict calibrate`: corrects the forecasts of a finished run with a small network that is
  fitted on training windows or on held-out days, never on validation or test labels. It writes
  `correction.pt` and `correction.json` into the run folder. `--frozen` scores a stored correction
  instead of fitting a new one. In Python: `fit_correction`, `Correction.apply`, `save` and `load`.
- `aggregate --corrected` and `ensemble --corrected` use the corrected results, and
  `ensemble --split val` averages validation predictions.
- **D2STGNN as a second model** (`train --model d2stgnn`, `visu_predict.D2STGNN`): a network that follows the
  road graph (Shao et al., VLDB 2022), to be averaged with V19. Unset options follow its authors' settings.
  Averaged with one V19 it lowers the test error from 2.925 to 2.850 on METR-LA, from 1.542 to 1.493 on PEMS-BAY
  and from 1.469 to 1.440 on PEMS-BAY with history (three seeds). With one hour of input an average of two D2STGNN does as well.
  Trained with `--history-lags` and corrected with the last 14 days (`calibrate`), one D2STGNN reaches 1.467 on PEMS-BAY, and
  1.437 averaged with one V19 treated the same way.
- `ensemble --weights`: one weight per run instead of a plain average.
- A test in other cities: V19 started from a Californian model against V19 from random weights, in Cape Town with one to nine
  weeks of readings (start: PEMS-BAY) and at 16 survey sites in Maputo (start: METR-LA). See `docs/results.md` and
  `results/transfer_2026_12.json`.
- Flowchart of the whole system on the front page, in English and Portuguese.
- `--curriculum-after`: near steps first only after some epochs on all steps, with a fresh start of the learning
  rate, as D2STGNN's authors train it on PEMS-BAY.
- Two experimental changes to the network. Neither improves V19 on METR-LA (validation, two seeds):
  - `--decoupled` (`STTransformer(decoupled=True)`): blocks of one spatial and one temporal layer
    that split the signal between them, after D2STGNN.
  - `--day-branch` (`STTransformer(day_branch=True)`): a small convolution network that reads the
    last 24 hours of every sensor and adds to the forecast, after LHMformer. Its input is the
    batch key `day`, from `load_st_benchmark(day_input=True)`.

### Changed
- `--batch-size`, `--lr-decay`, `--clip-grad` and `--curriculum-batches` now depend on the model when they are
  left out. For V19 and V18 nothing changes.
- `train` sets the seed before it builds the model, so a seed now fixes the start weights too.
- `aggregate` no longer averages runs trained with `--compile` and runs trained without it.
- Prediction files hold the name of their split, and `ensemble` refuses those of another split.
- `last.pt` also records the data options, so `evaluate` can score a run that is still training.
- **V19 was trained again without the fault of `--compile`** (see Fixed). Average test MAE: METR-LA 2.925
  (was 2.979), PEMS-BAY 1.542 (was 1.583), PEMS-BAY with history 1.469 (was 1.525). READMEs and
  `docs/results.md` show the new numbers and keep the old ones for reference. New files:
  `configs/v19_runs.json` (the runs) and `results/experiments_2026_12.json` (all their metrics).
- Research report and experiments of December 2026: V19 against the state of the art
  (`docs/research/2026-12-v19-vs-sota/`).
- The recipe for transfer to another network trains all weights. The old one trained only the sensor embeddings
  (`freeze_shared=True`), and that did worse in the test.

### Fixed
- **`--compile` no longer spoils the training.** PyTorch 2.11 compiled a wrong training pass for V19,
  and 13 of the 16 published V19 runs ended in biased weights. The package now switches off the
  compiler step behind it (`training.compile_model`) and refuses `--compile` with PyTorch 2.12 and
  2.13, where that does not help. READMEs and notebook no longer recommend `--compile`.
  `tools/check_training_pass.py` tests other PyTorch versions.
- `aggregate` groups runs made with an older version with new runs of the same configuration.

## [0.2.0] - 2026-10-01 - V19

The repository now holds V19 of the VISU traffic model. The 0.1.0 package (V14)
is available under the `v0.1.0` tag.

### Added
- `STTransformer`: node-level spatio-temporal Transformer (STAEformer family). Every
  (timestep, sensor) pair is a token; temporal attention per sensor, spatial attention
  across sensors, per-sensor output head. 1.26 M parameters on METR-LA.
- Standard METR-LA / PEMS-BAY benchmark protocol: DCRNN 70/10/20 window split, raw
  targets with zeros masked, train-only normalisation, MAE / RMSE / MAPE at 15 / 30 / 60
  minutes and averaged over all steps. Results are directly comparable with published tables.
- Optional inputs: same-time-yesterday / last-week history lags, a road-graph hop-distance
  attention prior, ERA5 weather, and public holidays.
- `adapt_to_graph()` to move a trained model to a network with a different number of sensors.
- `visu-predict` command with `download`, `baselines`, `train`, `evaluate`, `aggregate`,
  `ensemble`, `queue` and `weather` subcommands.
- Self-contained checkpoints: `best.pt` stores the model class, configuration and scaler,
  and `load_checkpoint()` rebuilds the model from that file alone.
- Seed statistics (`aggregate`) and prediction ensembles (`ensemble`).
- Weather files rebuilt from hourly ERA5 reanalysis in local time (`visu-predict weather`).
- `configs/paper_runs.json`, the queue that reproduces every published run.
- Colab notebook, `docs/results.md`, `docs/architecture.md`, `CONTRIBUTING.md`.
- Tests for the data protocol, model, training loop, CLI, queue runner and the V18 package;
  CI on Python 3.10 to 3.13.

### Changed
- The V18 `TrafficTransformer` package moved to `visu_predict.legacy` (optional
  `[legacy]` extra). It can be scored under the V19 protocol with `--model legacy`.
- Package version 0.2.0; the `torch` requirement is now `>=2.3`.

### Results (test MAE in mph, mean of 3 seeds)
- METR-LA: 2.98 average (V18: 3.82), 3.38 at 60 minutes.
- PEMS-BAY: 1.58 average (V18: 2.25); 1.53 with day/week history lags.
- See `docs/results.md` for the full tables and the comparison with published models.

## [0.1.0] - 2026-05-22

### Added
- Initial public release of the `visu_predict` Python package (V14 Colab notebook
  refactored into a package).
- Modules: `config`, `data`, `features.{weather,spatial}`,
  `models.{transformer,attention,positional,gnn,lr}`,
  `training.{train,losses,transfer}`, `utils`, `viz`, `runner`, `cli`.
- CLI: `visu-predict train --config <yaml> --data <csv>`.
- Example YAML configuration in `configs/example.yaml`.
- Smoke tests covering config, dataset, model forward pass, and losses.
- GitHub Actions CI matrix on Python 3.10 / 3.11 / 3.12.
- Bilingual README (English and European Portuguese).

[Unreleased]: https://github.com/almo-intellect/visu-predict/compare/v0.3.1...HEAD
[0.3.1]: https://github.com/almo-intellect/visu-predict/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/almo-intellect/visu-predict/compare/992f763...v0.3.0
[0.2.0]: https://github.com/almo-intellect/visu-predict/compare/v0.1.0...992f763
[0.1.0]: https://github.com/almo-intellect/visu-predict/releases/tag/v0.1.0
