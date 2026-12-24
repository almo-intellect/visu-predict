"""
VISU Predict: traffic forecasting for road sensor networks.

V20 of the VISU traffic model joins two networks: V19, a node-level spatio-temporal
Transformer (STAEformer family), and D2STGNN, which follows the road graph. Both are
evaluated under the standard METR-LA / PEMS-BAY protocol.

Forecast with a trained model (``visu-predict train --model v20``)::

    from visu_predict import V20

    table = V20.load("runs/<run>").forecast(readings)       # the last readings in, the next hour out

Train V19 from Python::

    from visu_predict import STTrainConfig, STTransformer, fit, load_st_benchmark

    data = load_st_benchmark("data", "METR-LA", device="cuda")
    model = STTransformer(num_nodes=data.num_nodes, steps_per_day=data.steps_per_day)
    results = fit(model, data, STTrainConfig(max_epochs=200), run_dir="runs/metr-la", device="cuda")
    print(results["test"]["h12"])   # 60-minute MAE / RMSE / MAPE

The previous model (V18 ``TrafficTransformer``) lives in :mod:`visu_predict.legacy`.
"""

__version__ = "0.3.0"

from .calibration import Correction, fit_correction
from .d2stgnn import D2STGNN
from .data import STDataBundle, ZScoreScaler, load_st_benchmark
from .metrics import horizon_metrics, masked_mae_loss, masked_metrics
from .model import GraphDistanceBias, STTransformer, build_model
from .training import STTrainConfig, evaluate, fit, load_checkpoint, naive_baselines, predict
from .v20 import V20

__all__ = [
    "D2STGNN",
    "V20",
    "Correction",
    "GraphDistanceBias",
    "STDataBundle",
    "STTrainConfig",
    "STTransformer",
    "ZScoreScaler",
    "__version__",
    "build_model",
    "evaluate",
    "fit",
    "fit_correction",
    "horizon_metrics",
    "load_checkpoint",
    "load_st_benchmark",
    "masked_mae_loss",
    "masked_metrics",
    "naive_baselines",
    "predict",
]
