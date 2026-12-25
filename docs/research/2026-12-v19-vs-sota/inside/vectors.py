"""How similar the vectors are that V19 has learned for the sensors, the times of day and the weekdays (METR-LA, mean of three trainings).
python vectors.py        (needs only the trained weights) -> vectors.npz with the arrays similar, clock and week, as in maps.npz

These are the lines that ran on 24 December 2026 for the page visu.almo.co.mz/estudos/predict. TRAININGS: the folder with the trainings
METR-LA_v19_s42 and so on (huggingface.co/almointellect/visu-predict)."""

import numpy as np

from visu_predict.training import load_checkpoint

TRAININGS, SENSORS = "trainings", 207


def unit(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)


sims, clocks, weeks = [], [], []
for s in (42, 43, 44):
    m, _, _ = load_checkpoint(f"{TRAININGS}/METR-LA_v19_s{s}/best.pt")
    # one vector per sensor: those of its twelve input steps, joined
    e = unit(m.adaptive_embedding.detach().cpu().numpy().transpose(1, 0, 2).reshape(SENSORS, -1))
    sims.append(e @ e.T)
    # times of day: means over half hours, minus the mean of the day
    c = m.tod_embedding.weight.detach().cpu().numpy().reshape(48, 6, -1).mean(1)
    c = unit(c - c.mean(0))
    clocks.append(c @ c.T)
    w = m.dow_embedding.weight.detach().cpu().numpy()
    w = unit(w - w.mean(0))
    weeks.append(w @ w.T)
sim = np.where(np.eye(SENSORS, dtype=bool), -9, np.mean(sims, 0))
np.savez_compressed("vectors.npz", similar=np.argsort(-sim, 1)[:, :5], clock=np.mean(clocks, 0), week=np.mean(weeks, 0))
print("vectors.npz written")
