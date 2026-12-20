"""Cross real onset features at the single frozen W. No model or fitting."""
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from rescore_population_credit import load, require, select


def pairs(rows):
    groups = defaultdict(list)
    for r in rows:
        event, sep, question = r["prompt"].partition(". ")
        require(sep and question and r["coverage"], "Unknown event or missing event support")
        groups[r["condition"], event].append((question, r))
    for group in groups.values():
        require(len(group) == 2 and group[0][0] != group[1][0], "Not a pair of questions")
        a, b = [v for _, v in group]
        require(a["target"] != b["target"], "Expected distinct roles")
        yield a, b
        yield b, a


def audit(directory, seed):
    import numpy as np
    import torch

    name = f"live{seed}_r1"
    rows = select(load(directory, name), "onset", arm="base")
    require(len(rows) == 32, "Incomplete stream")
    w = torch.load(directory / f"fit{seed}.pt", map_location="cpu",
                   weights_only=True)["weights"]["frozen"]
    ids = rows[0]["address"]["ids"]
    require(w.shape == (516, len(ids)), "Unexpected feature layout")
    features = {}
    for r in rows:
        with np.load(directory / name / "base_{condition}_{index}.npz".format(**r)) as data:
            x = torch.from_numpy(data["x"])
        require(ids == r["address"]["ids"] and x[384:512].norm() > 0, "Invalid onset")
        torch.testing.assert_close(x @ w, torch.tensor(r["address"]["scores"]))
        require(ids[int((x @ w).argmax())] == r["ids"][0], "Free ID mismatch")
        features[r["prompt"]] = x
    require(len(features) == len(rows), "Repeated prompt")
    for a, b in pairs(rows):
        x, y = features[a["prompt"]], features[b["prompt"]]
        variants = dict(original=(0, 0), population=(384, 512), direction=(384, 512),
                        afferent_history=(0, 128), transition=(128, 384),
                        sensory=(0, 384), rate=(512, 516), all=(0, 516))
        scores = {}
        for label, (start, end) in variants.items():
            z = x.clone()
            z[start:end] = y[start:end]
            if label == "direction":
                z[start:end] *= x[start:end].norm() / y[start:end].norm()
                torch.testing.assert_close(z[start:end].norm(), x[start:end].norm())
            s = z @ w
            require(bool(s.isfinite().all()), "Non-finite score")
            scores[label] = dict(winner=ids[int(s.argmax())], scores=s.tolist())
        require(scores["all"]["winner"] == b["ids"][0], "Donor mismatch")
        voice.record(stage="exchange", seed=seed, receiver=a["prompt"], donor=b["prompt"],
                     source_id=a["ids"][0], donor_id=b["ids"][0], source_target=a["target"],
                     donor_target=b["target"], ticks=[a["onset_ticks"], b["onset_ticks"]],
                     vocabulary=ids, variants=scores)


if __name__ == "__main__":
    voice.verify_limiter()
    import torch
    torch.set_num_threads(1)
    with torch.no_grad():
        for seed in (42, 43):
            audit(Path(sys.argv[1]), seed)
    voice.record(stage="checked", seeds=[42, 43])
