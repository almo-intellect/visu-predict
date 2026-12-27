"""
Command-line interface: ``visu-predict <command> [options]`` (or ``python -m visu_predict``).

    visu-predict forecast METR-LA --readings x.csv     # the next hour of every sensor, with the trained model from Hugging Face
    visu-predict download                              # METR-LA + PEMS-BAY into ./data
    visu-predict baselines --dataset METR-LA           # persistence / historical average
    visu-predict train --dataset METR-LA --model v20   # train + test V20, a V19 and a D2STGNN in one model
    visu-predict forecast runs/<run> --readings x.csv  # the same with a V20 of your own
    visu-predict train --dataset METR-LA               # one network: V19 (or --model d2stgnn)
    visu-predict combine runs/<V19> runs/<D2STGNN>     # make a V20 from trained runs
    visu-predict evaluate runs/<run>                   # re-score a trained run
    visu-predict calibrate runs/<run>                  # correct a trained run's forecasts
    visu-predict aggregate runs/                       # mean +/- sd over seeds
    visu-predict ensemble runs/<run1> runs/<run2> ...  # average several runs' predictions
    visu-predict queue --queue configs/paper_runs.json # many runs, a few at a time
    visu-predict weather --data data                   # rebuild the ERA5 weather files
"""

import argparse
import json
import sys

from . import __version__

EPILOG = """examples:
  visu-predict forecast METR-LA --readings latest.csv --out next_hour.csv
  visu-predict download --dest data
  visu-predict baselines --dataset METR-LA
  visu-predict train --dataset METR-LA --model v20 --precision bf16
  visu-predict train --dataset PEMS-BAY --model v20 --history-lags 288 2016 --precision bf16
  visu-predict forecast runs/<v20-run> --readings latest.csv --out next_hour.csv
  visu-predict train --dataset METR-LA --precision bf16 --save-predictions
  visu-predict train --dataset PEMS-BAY --history-lags 288 2016 --seed 43
  visu-predict evaluate runs/<run-name>
  visu-predict calibrate runs/<run-name>
  visu-predict aggregate runs/
  visu-predict ensemble runs/<run-seed42> runs/<run-seed43> runs/<run-seed44>

Run `visu-predict <command> --help` for the options of each command."""


class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """Show defaults only where they say something (not None / False / [])."""

    def _get_help_string(self, action):
        if action.default is None or action.default is False or action.default == []:
            return action.help
        return super()._get_help_string(action)


def add_data_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("data")
    g.add_argument("--dataset", required=True,
                   help="dataset name; reads <data>/<dataset>.csv (METR-LA, PEMS-BAY or your own)")
    g.add_argument("--data", "--data-dir", "--input-dir", dest="data_dir", default="data",
                   help="folder with the input files")
    g.add_argument("--out", "--output-dir", dest="out_dir", default="runs", help="folder for run outputs")
    g.add_argument("--run-name", default=None, help="sub-folder for this run (default: generated from the options)")
    g.add_argument("--device", default=None, help="cuda, cpu, mps, ... (default: cuda if available)")
    g.add_argument("--seed", type=int, default=42, help="random seed")
    g.add_argument("--batch-size", type=int, default=None, help="training batch size (recipe: 16, d2stgnn 32)")
    g.add_argument("--in-steps", type=int, default=12, help="input window length in steps")
    g.add_argument("--out-steps", type=int, default=12, help="forecast horizon in steps")
    g.add_argument("--weather", action="store_true", help="add weather inputs (build them with `visu-predict weather`)")
    g.add_argument("--weather-file", default=None, help="weather CSV (default: weather_<dataset>_era5_local.csv)")
    g.add_argument("--holidays", action="store_true", help="treat public holidays as an 8th day type")
    g.add_argument("--holiday-country", default=None, help="country code for --holidays (METR-LA / PEMS-BAY: US)")
    g.add_argument("--history-lags", type=int, nargs="*", default=[],
                   help="add the readings this many steps before each target, e.g. 288 2016 = "
                        "same time yesterday and last week on 5-minute data")
    g.add_argument("--scaler", choices=["all", "observed"], default="all",
                   help="compute the input mean and standard deviation from all training readings, or only "
                        "from the observed ones (a zero means missing)")
    g.add_argument("--holdout-days", type=int, default=0,
                   help="keep the last N days of training windows out of training, to fit a correction "
                        "on days the model has not seen (0 = off)")


def add_train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", choices=["v20", "st_transformer", "d2stgnn", "legacy", "baselines"], default="st_transformer",
                   help="v20 = V20: trains a V19 and a D2STGNN and joins them in one file (by their recipes, but the V19 for "
                        "24 epochs on METR-LA and 16 on PEMS-BAY, as in the published runs; with --history-lags both also get "
                        "a correction with the last 14 days; --precision is for V19, --epochs for a short trial); "
                        "st_transformer = V19; d2stgnn = D2STGNN, a graph network (it and v20 need "
                        "adj_<dataset>.pkl or .npy; it takes --dropout, --history-lags and the training options); "
                        "legacy = V18 (needs the [legacy] extra)")
    m = p.add_argument_group("model (st_transformer)")
    m.add_argument("--dim-input", type=int, default=24, help="value embedding size")
    m.add_argument("--dim-tod", type=int, default=24, help="time-of-day embedding size")
    m.add_argument("--dim-dow", type=int, default=24, help="day-of-week embedding size")
    m.add_argument("--dim-node", type=int, default=0, help="per-sensor embedding size")
    m.add_argument("--dim-adaptive", type=int, default=80, help="spatio-temporal adaptive embedding size")
    m.add_argument("--dim-exo", type=int, default=16, help="weather embedding size (with --weather)")
    m.add_argument("--ff-dim", type=int, default=256, help="feed-forward width")
    m.add_argument("--heads", type=int, default=4, help="attention heads")
    m.add_argument("--t-layers", type=int, default=3, help="temporal attention layers")
    m.add_argument("--s-layers", type=int, default=3, help="spatial attention layers")
    m.add_argument("--dropout", type=float, default=0.1, help="dropout rate")
    m.add_argument("--norm-first", action="store_true", help="pre-LayerNorm blocks instead of post-LN")
    m.add_argument("--graph-bias", action="store_true", help="road-graph hop-distance prior in spatial attention")
    m.add_argument("--graph-max-hops", type=int, default=6, help="hop distances beyond this share one bias")
    m.add_argument("--decoupled", action="store_true",
                   help="blocks of one spatial and one temporal layer that split the signal between them, instead "
                        "of all temporal layers before all spatial ones; needs as many --t-layers as --s-layers "
                        "(experimental)")
    m.add_argument("--day-branch", action="store_true",
                   help="add a small convolution branch that reads the last 24 hours of every sensor (experimental)")
    lg = p.add_argument_group("model (legacy)")
    lg.add_argument("--legacy-d-model", type=int, default=256, help="V18 model width")
    lg.add_argument("--legacy-layers", type=int, default=4, help="V18 encoder layers")
    lg.add_argument("--legacy-heads", type=int, default=8, help="V18 attention heads")
    t = p.add_argument_group("training (unset options follow the recipe of the model and dataset)")
    t.add_argument("--epochs", type=int, default=None,
                   help="maximum epochs (recipe: 200 METR-LA, 300 PEMS-BAY, d2stgnn 79; the V19 of a v20: 24 and 16)")
    t.add_argument("--patience", type=int, default=None,
                   help="early-stopping patience (recipe: 30 METR-LA, 20 PEMS-BAY, d2stgnn 79)")
    t.add_argument("--lr", type=float, default=None, help="learning rate (recipe: 1e-3, d2stgnn 2e-3)")
    t.add_argument("--weight-decay", type=float, default=None,
                   help="weight decay (recipe: 3e-4 METR-LA, 1e-4 PEMS-BAY, d2stgnn 1e-5)")
    t.add_argument("--milestones", type=int, nargs="*", default=None,
                   help="epochs where the learning rate drops (recipe: 20 30 METR-LA, 10 30 PEMS-BAY, "
                        "d2stgnn 1 30 38 46 54 62 70)")
    t.add_argument("--lr-decay", type=float, default=None,
                   help="learning-rate factor at each milestone (recipe: 0.1, d2stgnn 0.5)")
    t.add_argument("--optimizer", choices=["adam", "adamw"], default=None, help="(recipe: adam)")
    t.add_argument("--scheduler", choices=["multistep", "cosine", "none"], default=None, help="(recipe: multistep)")
    t.add_argument("--warmup-epochs", type=int, default=None, help="linear warm-up epochs (recipe: 0)")
    t.add_argument("--clip-grad", type=float, default=None,
                   help="gradient-norm clipping, 0 = off (recipe: 0, d2stgnn 5)")
    t.add_argument("--loss", choices=["masked_mae", "masked_huber"], default="masked_mae", help="training loss")
    t.add_argument("--curriculum-batches", type=int, default=None,
                   help="near steps first: the loss starts with step 1 and takes in one more step every N batches, "
                        "0 = all steps from the start (recipe: 0, d2stgnn 6 epochs, on PEMS-BAY 3)")
    t.add_argument("--curriculum-after", type=int, default=None, metavar="EPOCHS",
                   help="with --curriculum-batches: train this many epochs on all steps first; then the learning rate "
                        "starts again and the near steps come first (recipe: 0, d2stgnn on PEMS-BAY 30)")
    t.add_argument("--health-windows", type=int, default=0,
                   help="after every epoch, forecast N training windows and log the share of readings above the "
                        "forecast (train_above, healthy: 49 to 51.5%%); results.json gets the typical miss per "
                        "speed band, the log the largest one above 40 mph (healthy: at most 0.15) (0 = off)")
    t.add_argument("--precision", choices=["fp32", "tf32", "bf16", "fp16"], default="tf32",
                   help="bf16 is fastest on A100 / L4 GPUs; test metrics are always computed in full precision")
    t.add_argument("--compile", action="store_true", help="torch.compile the model (faster on GPU). Check a PyTorch version that is new to you with "
                        "tools/check_training_pass.py first")
    t.add_argument("--resume", action="store_true", help="continue an interrupted run (same --run-name)")
    t.add_argument("--save-predictions", action="store_true",
                   help="write val_predictions.npz and test_predictions.npz (needed by `visu-predict ensemble`)")
    t.add_argument("--no-test", action="store_true",
                   help="score the validation split only; use it while choosing between variants, "
                        "so the test split stays unseen")
    t.add_argument("--log-every", type=int, default=0, help="log every N batches (0 = once per epoch)")
    t.add_argument("--max-train-batches", type=int, default=None, help=argparse.SUPPRESS)
    t.add_argument("--max-eval-batches", type=int, default=None, help=argparse.SUPPRESS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="visu-predict",
        description="VISU Predict: traffic forecasting with a node-level spatio-temporal Transformer.",
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"visu-predict {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    def command(name: str, help: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, help=help, description=help, formatter_class=HelpFormatter)

    p = command("download", "download the METR-LA / PEMS-BAY input files")
    p.add_argument("--datasets", nargs="+", default=["METR-LA", "PEMS-BAY"], choices=["METR-LA", "PEMS-BAY"],
                   help="datasets to fetch")
    p.add_argument("--dest", default="data", help="target folder")
    p.add_argument("--force", action="store_true", help="download again even if the files exist")
    p.set_defaults(func=cmd_download)

    p = command("baselines", "score the persistence and historical-average baselines")
    add_data_args(p)
    p.set_defaults(func=cmd_baselines)

    p = command("train", "train a model and report its test metrics (standard protocol)")
    add_data_args(p)
    add_train_args(p)
    p.set_defaults(func=cmd_train)

    p = command("combine", "make a V20 from runs that are trained already")
    p.add_argument("runs", nargs="+", metavar="RUN", help="run folders of the same dataset, normally one V19 and one D2STGNN; "
                                                          "their corrections with history are taken along")
    p.add_argument("--data", "--data-dir", dest="data_dir", default="data", help="folder with the input files")
    p.add_argument("--out", default="v20.pt", help="file to write")
    p.add_argument("--weights", type=float, nargs="+", default=None, metavar="W",
                   help="one weight per run, in the same order (default: all equal)")
    p.add_argument("--device", default=None, help="cuda, cpu, ... (default: cuda if available)")
    p.set_defaults(func=cmd_combine)

    p = command("forecast", "forecast the next steps of every sensor from the latest readings, with a V20")
    p.add_argument("model", help="METR-LA or PEMS-BAY for the trained model from Hugging Face (downloaded once), or a V20 file, or the "
                                 "folder of a V20 run")
    p.add_argument("--readings", required=True, metavar="CSV",
                   help="table like the training data: local time in the first column, one column per sensor, 0 or empty = "
                        "missing. One hour is enough, a V20 with history needs the last 15 days")
    p.add_argument("--at", default=None, metavar="TIME",
                   help='forecast from this time, e.g. "2017-06-30 08:00", without looking at later rows (default: the last row)')
    p.add_argument("--out", default=None, metavar="CSV", help="write the forecast to this file (default: print it)")
    p.add_argument("--device", default=None, help="cuda, cpu, ... (default: cuda if available)")
    p.set_defaults(func=cmd_forecast)

    p = command("evaluate", "re-score a trained run on the test or validation split")
    p.add_argument("run", help="run folder (uses its best.pt or v20.pt), a checkpoint file, or METR-LA or PEMS-BAY for the trained "
                               "model from Hugging Face")
    p.add_argument("--data", "--data-dir", dest="data_dir", default="data", help="folder with the input files")
    p.add_argument("--dataset", default=None, help="override the dataset recorded in the run")
    p.add_argument("--device", default=None, help="cuda, cpu, ... (default: cuda if available)")
    p.add_argument("--precision", choices=["fp32", "tf32", "bf16"], default=None,
                   help="default: tf32 on GPU, fp32 on CPU; a V20 is always scored in fp32")
    p.add_argument("--split", choices=["test", "val"], default=None,
                   help="which windows to score (default: test; must be given for runs trained with --no-test)")
    p.add_argument("--batch-size", type=int, default=64, help="evaluation batch size")
    p.add_argument("--save-predictions", metavar="NPZ", default=None, help="write the predictions to this file")
    p.add_argument("--record", action="store_true",
                   help="add the metrics to the run's results.json if it has none for this split, so that "
                        "`visu-predict aggregate` finds them")
    p.add_argument("--json", metavar="FILE", default=None, help="write the metrics to this JSON file")
    p.set_defaults(func=cmd_evaluate)

    p = command("calibrate", "correct the forecasts of trained runs with a small network fitted on training data")
    p.add_argument("runs", nargs="+", metavar="RUN", help="run folder; correction.pt and correction.json go there")
    p.add_argument("--data", "--data-dir", dest="data_dir", default="data", help="folder with the input files")
    p.add_argument("--device", default=None, help="cuda, cpu, ... (default: cuda if available)")
    p.add_argument("--history", choices=["auto", "on", "off"], default="auto",
                   help="let the correction also read yesterday, last week, the last 14 days and the average of "
                        "the training period (auto: only for runs trained with --history-lags)")
    p.add_argument("--fit-on", choices=["train", "holdout"], default="train",
                   help="fit on training windows, or on the days that --holdout-days kept out of training")
    p.add_argument("--fit-from", metavar="OTHER_RUN", default=None,
                   help="fit on the forecasts of this run and apply the result to every RUN")
    p.add_argument("--fit-windows", type=int, default=4096, metavar="N",
                   help="number of windows to forecast for the fit, chosen at random (0 = all)")
    p.add_argument("--rows", type=int, default=None, metavar="N",
                   help="number of (window, sensor) pairs to fit on (default: 120000, with history 60000)")
    p.add_argument("--passes", type=int, default=None, metavar="N",
                   help="passes over these pairs (default: 6, with history 10)")
    p.add_argument("--frozen", action="store_true",
                   help="score the correction.pt of every RUN as it is instead of fitting a new one; the options "
                        "of the fit then have no effect")
    p.add_argument("--score", choices=["val", "test"], default="val",
                   help="test also scores the test split and writes test_predictions_corrected.npz; "
                        "val never reads the test split")
    p.add_argument("--save-predictions", action="store_true", help="write val_predictions_corrected.npz")
    p.set_defaults(func=cmd_calibrate)

    p = command("aggregate", "mean and standard deviation over runs that differ only by seed")
    p.add_argument("runs", nargs="+", help="run folders, or folders containing runs")
    p.add_argument("--split", choices=["test", "val"], default="test",
                   help="val compares runs made with `train --no-test`")
    p.add_argument("--corrected", action="store_true", help="use the results of `visu-predict calibrate`")
    p.add_argument("--json", metavar="FILE", default=None, help="also write the statistics to this file")
    p.set_defaults(func=cmd_aggregate)

    p = command("ensemble", "score the average of several runs' predictions")
    p.add_argument("runs", nargs="+", help="run folders with saved predictions")
    p.add_argument("--weights", type=float, nargs="+", default=None, metavar="W",
                   help="one weight per run, in the same order (default: all equal); choose them with --split val")
    p.add_argument("--split", choices=["test", "val"], default="test", help="which predictions to average")
    p.add_argument("--corrected", action="store_true", help="use the predictions of `visu-predict calibrate`")
    p.add_argument("--json", metavar="FILE", default=None, help="also write the result to this file")
    p.set_defaults(func=cmd_ensemble)

    p = command("queue", "run many trainings from a JSON queue, a few at a time on one GPU")
    p.add_argument("--queue", required=True, help="JSON list of {name, args}, e.g. configs/paper_runs.json")
    p.add_argument("--data", "--data-dir", dest="data_dir", default="data", help="folder with the input files")
    p.add_argument("--out", "--output-dir", dest="out_dir", default="runs", help="folder for run outputs")
    p.add_argument("--max-concurrent", type=int, default=2, help="runs sharing the GPU at once")
    p.add_argument("--common", default="--save-predictions",
                   help="options given to every run (a run's own args take precedence)")
    p.add_argument("--poll", type=float, default=120, help="seconds between status checks")
    p.add_argument("--busy-minutes", type=float, default=15.0,
                   help="leave runs alone whose log changed this recently (another process owns them)")
    p.add_argument("--stagger", type=float, default=15.0, help="seconds between launches")
    p.set_defaults(func=cmd_queue)

    p = command("weather", "build hourly ERA5 weather files (Open-Meteo) for a dataset")
    p.add_argument("--data", "--data-dir", dest="data_dir", default="data", help="folder with <dataset>.csv")
    p.add_argument("--datasets", nargs="+", default=["METR-LA", "PEMS-BAY"], help="datasets to cover")
    p.add_argument("--out", dest="out_dir", default=None, help="output folder (default: the data folder)")
    p.add_argument("--lat", type=float, default=None, help="latitude, for datasets without a built-in location")
    p.add_argument("--lon", type=float, default=None, help="longitude")
    p.add_argument("--tz", default=None, help="IANA timezone of the traffic timestamps, e.g. Africa/Maputo")
    p.set_defaults(func=cmd_weather)
    return parser


# =============================================================================
# Command handlers
# =============================================================================

def _device(a) -> str:
    if a.device:
        return a.device
    from .benchmark import default_device

    return default_device()


def cmd_download(a) -> int:
    from .download import download

    download(a.datasets, a.dest, force=a.force)
    print(f"\nData ready in {a.dest}/. Next: visu-predict baselines --dataset {a.datasets[0]} --data {a.dest}")
    return 0


def cmd_baselines(a) -> int:
    from .benchmark import run_baselines

    a.device = _device(a)
    run_baselines(a)
    return 0


def cmd_train(a) -> int:
    from .benchmark import run_train

    a.device = _device(a)
    run_train(a)
    return 0


def cmd_combine(a) -> int:
    from .v20 import run_combine

    a.device = _device(a)
    run_combine(a)
    return 0


def cmd_forecast(a) -> int:
    from .v20 import run_forecast

    a.device = _device(a)
    run_forecast(a)
    return 0


def cmd_evaluate(a) -> int:
    from .benchmark import run_evaluate

    a.device = _device(a)
    run_evaluate(a)
    return 0


def cmd_calibrate(a) -> int:
    from .calibration import run_calibrate

    a.device = _device(a)
    run_calibrate(a)
    return 0


def cmd_aggregate(a) -> int:
    from .analysis import aggregate, find_runs, format_aggregate

    runs = find_runs(a.runs, a.split, a.corrected)
    if not runs:
        print(f"no finished runs with {a.split} metrics found (folders with a "
              f"{'correction' if a.corrected else 'results'}.json)", file=sys.stderr)
        return 1
    groups = aggregate(runs, a.split, a.corrected)
    print(format_aggregate(groups, a.split, a.corrected))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(groups, f, indent=1)
    return 0


def cmd_ensemble(a) -> int:
    from .analysis import ensemble, format_ensemble

    result = ensemble(a.runs, a.split, a.corrected, a.weights)
    print(format_ensemble(result))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(result, f, indent=1)
    return 0


def cmd_queue(a) -> int:
    from .job_queue import run_queue

    outcome = run_queue(a.queue, a.data_dir, a.out_dir, max_concurrent=a.max_concurrent, common=a.common,
                        poll=a.poll, busy_minutes=a.busy_minutes, stagger=a.stagger)
    return 0 if all(outcome.values()) else 1


def cmd_weather(a) -> int:
    from .weather import build_weather

    if (a.lat is not None or a.lon is not None or a.tz) and len(a.datasets) != 1:
        print("--lat/--lon/--tz describe one dataset: pass exactly one name with --datasets", file=sys.stderr)
        return 2
    for ds in a.datasets:
        build_weather(ds, a.data_dir, a.out_dir, lat=a.lat, lon=a.lon, tz=a.tz)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
