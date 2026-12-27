"""
Trained models by name, from https://huggingface.co/almointellect/visu-predict.

``V20.from_pretrained("METR-LA")`` and the commands ``forecast`` and ``evaluate`` download the best model of a benchmark
network when they first need it (METR-LA 7 MB, PEMS-BAY 19 MB) and find it in the cache of ``huggingface_hub`` from then on.
"""

import os

REPO = "almointellect/visu-predict"
REVISION = "v20"            # a tag, so that later changes of the page cannot break this version of the package
MODELS = {"METR-LA": "METR-LA/v20.pt", "PEMS-BAY": "PEMS-BAY/v20.pt"}


def trained_model(name: str) -> str:
    """The file of the best model for the benchmark network ``name``. A model file or run folder of that name on this computer goes
    first, and a name without a trained model comes back as it is."""
    here = os.path.isfile(name) or any(os.path.exists(os.path.join(name, file)) for file in ("v20.pt", "best.pt"))
    if here or name.upper() not in MODELS:
        return name
    from huggingface_hub import hf_hub_download

    return hf_hub_download(REPO, MODELS[name.upper()], revision=REVISION)
