"""train.py - train one CNN branch on synthetic data and compare it with a predict-zero baseline.

Run:  python train.py        (needs branches.py and generator.py in the same folder)
Ratio < 1.0 for a target means the model beats always predicting 0 for that target.
"""
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from branches import SideNet, TopNet, evaluate, train_epoch
from generator import LinkConfig, PairedLinks, sample_theta, targets

VIEW = "side"        # "side" or "top"
QUICK = True         # coarse images (0.04 mm/px) for fast runs; False = full resolution
N_TRAIN, N_VAL = 1500, 100
EPOCHS, BATCH, LR = 15, 8, 1e-3
TRAIN_DEFECT_RATE = 0.5   # more defects while training; validation keeps the default 25%


def cache(ds, name):
    """Render once and keep in memory: each index always gives the same image anyway."""
    t = time.time()
    print(f"rendering {len(ds)} {name} samples ...", flush=True)
    xs, ys = zip(*[ds[i] for i in range(len(ds))])
    print(f"  done in {time.time() - t:.0f} s", flush=True)
    return TensorDataset(torch.stack(xs), torch.stack(ys))


def baseline(n, seed, view, cfg):
    """Mean absolute error of always predicting 0, on the same validation links."""
    k = 0 if view == "side" else 1
    Y = np.stack([targets(sample_theta(np.random.default_rng([seed, i]), cfg))[k] for i in range(n)])
    return np.abs(Y).mean(0)


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = LinkConfig(px_mm=0.04, side_hw=(192, 304), top_hw=(208, 304)) if QUICK else LinkConfig()
    tr = DataLoader(cache(PairedLinks(N_TRAIN, seed=0, view=VIEW, cfg=cfg, defect_rate=TRAIN_DEFECT_RATE),
                          "train"), batch_size=BATCH, shuffle=True)
    va = DataLoader(cache(PairedLinks(N_VAL, seed=1000, view=VIEW, cfg=cfg), "validation"), batch_size=BATCH)

    model = (SideNet() if VIEW == "side" else TopNet()).to(dev)
    base = dict(zip(model.targets, baseline(N_VAL, 1000, VIEW, cfg)))
    print("predict-zero baseline:", {k: round(float(v), 3) for k, v in base.items()}, flush=True)

    opt = torch.optim.AdamW(model.parameters(), LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best = float("inf")
    for ep in range(EPOCHS):
        t = time.time()
        loss = train_epoch(model, tr, opt, dev)
        sched.step()
        mae = evaluate(model, va, dev)
        ratio = {k: mae[k] / base[k] for k in mae}
        mean_ratio = float(np.mean(list(ratio.values())))
        print(f"epoch {ep:2d}  loss {loss:6.3f}  {time.time() - t:4.0f}s  mean ratio {mean_ratio:.2f}  | " +
              "  ".join(f"{k.replace('_mm', '').replace('_deg', '')} {mae[k]:.3f} ({ratio[k]:.2f}x)" for k in mae),
              flush=True)
        if mean_ratio < best:
            best = mean_ratio
            torch.save(model.state_dict(), f"{VIEW}_branch.pt")
    print(f"best mean ratio {best:.2f}; weights saved to {VIEW}_branch.pt")