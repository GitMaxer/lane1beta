"""Cross-state readout audit using saved TRAIN-only teacher trajectories."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def paircode(u, e):
    """Second-order coincidence in the existing two halves of E."""
    left, right = np.split(e, 2, axis=0)
    return norm(np.concatenate(((u @ left)**2, (u @ right)**2), axis=-1))


def code(record, e):
    src = record["source"]
    a = record["activity"]
    ff = record["ff"]
    # Reconstruct the tick-resolved mass independently of the torch probe.
    mass = np.stack([(a*(src == i)).sum(axis=-1) for i in range(ff.shape[1])], axis=-1)
    ticks = mass[:, :, None] * ff
    t = len(ticks)
    bins = len(record["field"])
    field = np.stack([ticks[i*t//bins:((i+1)*t+bins-1)//bins].mean(0) for i in range(bins)])
    np.testing.assert_allclose(field, record["field"], rtol=2e-6, atol=1e-6)
    u = norm(field.sum(axis=(0,1)))
    analog = norm(ff.mean(axis=(0,1)))
    zones = field.sum(axis=0)
    emitted = (src >= 0)
    active = (a * emitted).sum(axis=0)
    return {
        "decoder": record["features"].reshape(-1),
        "presented_oracle": record["input"].reshape(-1),
        "ff_oracle": analog,
        "ff_coincidence": u,
        "zone_time": norm(field.flatten()),
        "zonal": norm(zones.flatten()),
        "population": norm(active),
        "second": paircode(u, e),
        "outer": np.outer(u, u).flatten(),
        "second_unlatched_oracle": paircode(analog, e),
    }


def collect(path, name, e):
    rows = []
    for p in sorted(path.glob(name + "_*.npz")):
        with np.load(p, allow_pickle=False) as data:
            r = dict(data)
        rows.append((r, code(r, e)))
    if not rows:
        raise ValueError(f"No data for {name}")
    keys = [(int(r["pair"]),int(r["position"]),int(r["target"])) for r,_ in rows]
    return keys, np.array([bool(r["observed"]) for r,_ in rows]), {
        k:np.stack([vecs[k] for _,vecs in rows]).astype(np.float64) for k in rows[0][1]}


def transfer(x, h, observed, target, classes, exclude):
    y = np.eye(classes)[target] - 1/classes
    usable = np.linalg.norm(x,axis=1)>0
    z = x[usable]
    weights = z.T @ np.linalg.solve(z @ z.T + 1e-3*np.eye(len(z)), y[usable])
    sc = h @ weights
    predicted = sc.argmax(axis=1)
    cos = np.sum(norm(h)*norm(x), axis=1)
    valid = ~exclude & observed
    rank = (sc>sc[np.arange(len(sc)),target,None]).sum(axis=1)+1
    return dict(correct=int(((predicted==target)&valid).sum()), available=int(valid.sum()),
                n=int((~exclude).sum()), median_cos=float(np.median(cos[valid])),
                median_rank=float(np.median(rank[valid])), per_row_rank=np.where(observed,rank,-1).tolist(),
                per_row_cos=cos.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    args = parser.parse_args()
    with np.load(args.path/"frozen.npz") as fixed:
        e, ids = fixed["E"], fixed["ids"]
    keys, support, x = collect(args.path,"independent",e)
    target = np.array([k[-1] for k in keys])
    records = dict(keys=keys, train_observed=support.tolist(), conditions={})
    for name in ("forward","reverse"):
        k, observed, h = collect(args.path,name,e)
        if k != keys:
            raise ValueError("Mismatch in matched teacher prefixes")
        # First utterance has no previous turn. Exclude it from warm transfer.
        exclude = np.array([i == (keys[0 if name=="forward" else -1][0]) for i,_,_ in keys])
        result = {key:transfer(v, h[key],observed,target,len(ids),exclude) for key,v in x.items()}
        records["conditions"][name] = result
        print(name, [(k,v["correct"],v["available"],v["n"],round(v["median_cos"],3)) for k,v in result.items()])
    (args.path.parent/"transfer_audit.json").write_text(json.dumps(records,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    main()
