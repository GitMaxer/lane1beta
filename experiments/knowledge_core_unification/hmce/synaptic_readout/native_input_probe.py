"""Opt-in front-end transfer gate. No HKB access, physical ticks or native updates."""

import argparse
import json
import random
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from hmce.vsa2_stage3 import native_input as source
from hmce.vsa2_stage3.corpus import rows
from hmce.vsa2_stage3.producer import fit, normalized

from ..schema import LABELS
from .weights_probe import PARENTS, SLOTS

STAGE3 = "238f311ebcd3349948b1a29302c04ceaaa0a54b5"
SEEDS = (8311, 8317)
MODES = ("stock64", "ordered256", "scrambled256")


def residual_axes(x, labels, query):
    """Remove only the three between-state directions fitted on training inputs."""
    center = x.mean(0)
    state = np.stack([x[labels % SLOTS == s].mean(0) - center for s in range(SLOTS)])
    _, d, v = np.linalg.svd(state, full_matrices=False)
    span = v[: SLOTS - 1][d[: SLOTS - 1] > 1e-8]

    def features(a):
        u = a - center
        return normalized(u - (u @ span.T) @ span)

    train = features(x)
    prototypes = np.stack([train[labels // SLOTS == k].mean(0) for k in range(PARENTS)])
    return features(query) @ normalized(prototypes).T


def calibration(scores, state, y):
    """Same threshold grid and joint precision requirement as the Stage 3 producer."""
    order = np.argsort(-scores, axis=1, kind="stable")
    v = np.take_along_axis(scores, order[:, :2], axis=1)
    margin = v[:, 0] - v[:, 1]
    correct = order[:, 0] * SLOTS + state == y
    grid = np.linspace(0, 1, 21)
    best = None
    for a in np.r_[0, np.quantile(v[:, 0], grid)]:
        for m in np.r_[0, np.quantile(margin, grid)]:
            active = (v[:, 0] >= a) & (margin >= m)
            n = int(active.sum())
            if n >= 8 and correct[active].mean() >= 0.9:
                best = max(best or (0, 0, 0), (n, float(a), float(m)))
    return best[1:] if best else None


def measure(scores, state, y, threshold, *, joint=None):
    known = y >= 0
    order = np.argsort(-scores, axis=1, kind="stable")
    top = order[:, 0]
    axis = top == y // SLOTS
    correct = known & axis & (state == y % SLOTS)
    # The joint producer's calibration margin uses the two best full
    # hypotheses, even when both refer to the same parent category.
    values = scores if joint is None else joint
    v = np.sort(values, axis=1)[:, -2:][:, ::-1]
    accept = (
        np.zeros(len(y), bool)
        if threshold is None
        else ((v[:, 0] >= threshold[0]) & ((v[:, 0] - v[:, 1]) >= threshold[1]))
    )
    return {
        "n": int(known.sum()),
        "calibrated": threshold is not None,
        "axis1": int(axis.sum()),
        "axis2": int((order[:, :2] == (y // SLOTS)[:, None]).any(1).sum()),
        "state": int((known & (state == y % SLOTS)).sum()),
        "joint": int(correct.sum()),
        "admitted": int(accept.sum()),
        "qualified": int((accept & correct).sum()),
        "unsurveyed": int((~known).sum()),
        "unsurveyed_admitted": int((accept & ~known).sum()),
    }


def probe(x, y, groups, train, cal, held):
    model = fit(x[train], y[train], groups[train], x[cal], y[cal])
    # The joint head determines polarity in both arms. Distinct axes
    # are ranked by their best whole joint proposal in the first arm.
    joint = model.score(x)
    state = joint.argmax(1) % SLOTS
    scores = joint.reshape(len(y), PARENTS, SLOTS).max(2)
    projected = residual_axes(x[train], y[train], x)
    threshold = calibration(projected[cal], state[cal], y[cal])
    return {
        "joint": measure(
            scores[held], state[held], y[held], model.threshold, joint=joint[held]
        ),
        "projected": measure(projected[held], state[held], y[held], threshold),
    }


@torch.no_grad()
def experiment(root, seed, records):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    core = source.Flat(
        root,
        workers=1,
        cpu_threads=1,
        seed=seed,
        cortical_shape=(2, 128),
        speech_representation="coincidence",
        collect_telemetry=False,
    )
    try:
        if (
            set(core._id_to_token_raw) != set(range(50257))
            or core.temporal_mode != "normal"
        ):
            raise RuntimeError("expected complete stock BPE and normal temporal mode")
        start = source.clocks(core)
        samples = [source.extract(core, r["text"])[0] for r in records]
        if start != source.clocks(core):
            raise AssertionError("physical time advanced")
    finally:
        core.close()
    y = np.array(
        [r["axis"] * SLOTS + r["state"] if r["axis"] >= 0 else -1 for r in records]
    )
    groups = np.array([r["group"] for r in records])
    split = [
        np.array([r["split"] == s for r in records]) for s in ("fit", "cal", "held")
    ]
    if sum(len(set(groups[s])) for s in split) != len(set(groups)):
        raise ValueError("source group leakage")
    held = split[-1]
    result = {}
    for mode in MODES:
        x = np.stack([r[mode] for r in samples])
        if mode == "stock64":
            top = np.argsort(-x[held], axis=1)[:, :2]
            result["raw_axis2"] = int((top == (y[held] // SLOTS)[:, None]).any(1).sum())
        result[mode] = probe(x, y, groups, *split)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bpe", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    from hmce.schema import LABELS as SOURCE_LABELS

    h = sha256()
    for path in sorted(Path(source.__file__).parent.glob("*.py")):
        data = path.read_bytes().replace(b"\r\n", b"\n")
        h.update(path.name.encode() + b"\x00" + sha256(data).digest())
    if (
        h.hexdigest()
        != "c332c47c86ec88f8f0d16605133cddd9c7657f15b3e3ffd1197a43ba3664cadd"
    ):
        raise RuntimeError(f"Expected HMCE2 Stage 3 from {STAGE3}. See README.")
    if tuple(LABELS) != tuple(SOURCE_LABELS):
        raise ValueError("HMCE category mismatch")
    torch.set_num_threads(1)
    records = list(rows())
    data = {
        "source": STAGE3,
        "bpe": source.ASSETS,
        "seeds": list(SEEDS),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "rows": [],
    }
    for seed in SEEDS:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "data" / "gpt2"
            dest.mkdir(parents=True)
            for name, digest in source.ASSETS.items():
                b = (args.bpe / name).read_bytes()
                if sha256(b).hexdigest() != digest:
                    raise ValueError("tokenizer asset mismatch")
                (dest / name).write_bytes(b)
            data["rows"].append(experiment(root, seed, records))
    if args.check:
        expected = json.loads(Path(__file__).with_name("native_input.json").read_text())
        if data != expected:
            raise SystemExit("Native input diagnostic differs")
        print("Exact native input replay")
    else:
        print(json.dumps(data, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
