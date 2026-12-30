"""Small frozen CPU components. No Flat, token output, owner learning or checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .zone_probe import _panel, _sample
from .zones import ZoneBank

SEEDS = (8707, 8731, 8741, 8761, 8779, 8803)
EVIDENCE = Path(__file__).with_name("evidence") / "zone_native.json"


def _physiology(x, seed):
    import torch

    from ziwago.config import EncoderCfg, USNeuronCfg
    from ziwago.core.dendrite import DendriticTree
    from ziwago.core.neuron import USNeuronPool
    from ziwago.core.sdr import LCASparseEncoder
    from ziwago.cortex.moe_cortex import CorticalSynapticMesh

    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        size = 64
        n = len(x)
        encoder = LCASparseEncoder(64, EncoderCfg(n_sdr=size, active_frac=0.125), seed)
        dendrite = DendriticTree(size, 64, seed=seed + 1)
        dendrite.center_basal_drive = True
        pool = USNeuronPool(size, USNeuronCfg(sigma=0.0, background_poisson_hz=0.0))
        pool.reset_state(n)
        mesh = CorticalSynapticMesh(2, size, seed=seed + 2)
        drive = torch.from_numpy(x.astype(np.float32))
        sdr = encoder.encode(drive, learn=False)
        zero = torch.zeros_like(sdr)
        spikes = zero
        traces = []
        for tick in range(16):
            g = dendrite.step(drive, spikes)
            spikes = pool.step(0.8 * g, zero, zero).s
            state = mesh.integrate(
                torch.stack((sdr, spikes)), torch.tensor([0.5, 0.5]), None, tick
            )
            traces.append(torch.stack((sdr, g, spikes, state.activity)))
        return torch.stack(traces).mean(0).numpy()


def _decode(features, y, n):
    x = features.astype(float)
    x -= x[:n].mean(0)
    x /= np.sqrt(np.mean(np.sum(x[:n] ** 2, axis=1))) + 1e-10
    weights = np.linalg.solve(
        x[:n].T @ x[:n] + 0.01 * np.eye(x.shape[1]), x[:n].T @ np.eye(16)[y[:n]]
    )
    score = x[n:] @ weights
    decided = np.sum(score >= np.max(score, axis=1, keepdims=True) - 1e-8, axis=1) == 1
    return int(np.sum((score.argmax(1) == y[n:]) & decided)), int(np.sum(~decided))


def _run(seed):
    train, _ = _panel(seed, "mixed")
    # Reconstruct the panel input generator, excluding the output labels from the cue.
    perm = np.random.default_rng((seed, 5)).permutation(16)
    patterns = (1 - 2 * ((np.arange(16)[:, None] >> np.arange(4)) % 2))[perm]
    signs = np.repeat(patterns, 16, axis=1)
    rng = np.random.default_rng((seed, 77))
    y = np.tile(np.arange(16), 8)
    queries = [_sample(rng, signs[i], "mixed") for i in y]
    cue = rng.uniform(-1, 1, 64)
    cue /= np.linalg.norm(cue)
    binding = rng.choice([-1.0, 1.0], size=(16, 64))

    def signal(bank):
        # Bind every candidate to an independent role in the same 64D frame.
        rows = np.stack(
            [(bank.read(q, cue).evidence * binding).sum(0) for q in queries]
        )
        return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-10)

    signals = {
        k: signal(ZoneBank(train, k))
        for k in (
            "five",
            "nine",
            "adaptive",
            "compact",
            "scaled",
            "projected",
            "covariant",
        )
    }
    signals["blocked"] = np.zeros_like(signals["five"])
    for key in ("adaptive", "covariant"):
        swapped = signals[key].copy()
        swapped[64:] = np.roll(swapped[64:], 1, axis=0)
        signals["swapped_" + key] = swapped
    # Hold inputs, receiver, tick schedule and energy fixed. No plasticity.
    x = np.vstack([cue + v for v in signals.values()])
    x = 6 * x / np.linalg.norm(x, axis=1, keepdims=True)
    physical = _physiology(x, seed)
    results = {}
    for i, name in enumerate(signals):
        sl = slice(i * len(y), (i + 1) * len(y))
        groups = {
            "input": x[sl],
            **dict(
                zip(("sdr", "dendrite", "spikes", "mesh"), physical[:, sl], strict=True)
            ),
        }
        results[name] = {k: _decode(v, y, 64) for k, v in groups.items()}
        results[name]["spike_rate"] = float(groups["spikes"].mean())
    return results


def evaluate():
    logs = [_run(s) for s in SEEDS]
    return {
        "seeds": list(SEEDS),
        "test_per_seed": 64,
        "arms": {
            arm: {
                k: round(float(np.mean([r[arm][k] for r in logs])), 7)
                if k == "spike_rate"
                else np.sum([r[arm][k] for r in logs], axis=0).tolist()
                for k in logs[0][arm]
            }
            for arm in logs[0]
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = evaluate()
    if args.check and json.loads(EVIDENCE.read_text(encoding="utf-8")) != report:
        raise SystemExit("Native component replay differs")
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
