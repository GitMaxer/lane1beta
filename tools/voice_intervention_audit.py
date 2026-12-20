"""Matched teacher-state counterfactuals. No generation or saved weight changes."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from voice_sequence_audit import recurrence, codes, np, norm


def audit(path):
    with np.load(path / "frozen.npz") as f:
        e, t, ids, original = [f[k] for k in ("E", "T", "ids", "W")]
    keys, support, x = codes(path, "independent", e, t)
    target = np.array([k[-1] for k in keys])
    if not support.all():
        raise ValueError("Incomplete independent trajectory")
    y = np.eye(len(ids))[target] - 1 / len(ids)
    train = x["grounded_history"]
    w = train.T @ np.linalg.solve(train @ train.T + 1e-3*np.eye(len(train)), y)
    result = {}
    for name in ("forward","reverse"):
        k, observed, h = codes(path, name, e, t)
        if k != keys:
            raise ValueError("Mismatched positions")
        warm = np.array([i != keys[0 if name=="forward" else -1][0] for i,_,_ in keys])
        valid = observed & warm
        full = h["grounded_history"]
        u = full[:,:64]
        shifted = np.roll(u,1,axis=1)
        # Intervene on weights' inputs. The W and recorded physical trajectory
        # are identical within all counterfactuals for the new representation.
        native = []
        afferent = []
        onset_identical = []
        post_cells = []
        support_by_tick = []
        raster = []
        for p in sorted(path.glob(name + "_*.npz")):
            with np.load(p) as r:
                a = r["activity"]
                src = r["source"]
                spikes = r["raster"]
                ff = r["ff"]
                for zone in range(ff.shape[1]):
                    if np.any((src == zone).any(-1) & ~(spikes[:,zone] > 0).any(-1)):
                        raise ValueError("Winner without physical spike in its zone")
                support_by_tick.append(int((src>=0).any(-1).sum()))
                post_cells.append(int((src>=0).sum()))
                raster.append(spikes.sum(0).reshape(-1))
                onset_identical.append(bool(np.array_equal(ff[:,0], ff[:,1])))
                afferent.append(norm(ff.mean((0,1))))
                native.append(r["features"] @ original)
        reference = full @ w
        raw = np.stack(raster)
        raw_scores = np.stack(native)
        pre = recurrence(np.stack(afferent), keys, e, memory=True)
        probes = dict(archived_population=raw_scores,
                      coincidence=reference,
                      no_post=full[:,:384] @ w[:384],
                      no_history=h["no_history"] @ w,
                      rotate_ff=np.column_stack((recurrence(shifted, keys, e, memory=True),
                                                 full[:,384:])) @ w,
                      ungated_relay_oracle=pre @ w[:384],
                      only_post=full[:,384:] @ w[384:])
        per_case = {}
        for case, scores in probes.items():
            winner = scores.argmax(1)
            truth = scores[np.arange(len(scores)),target]
            others = scores.copy()
            others[np.arange(len(scores)),target] = -np.inf
            margin = truth - others.max(1)
            per_case[case] = dict(correct=int((valid & (winner==target)).sum()),
                                  changed_from_candidate=int((valid & (winner!=reference.argmax(1))).sum()),
                                  median_margin=float(np.median(margin[valid])),
                                  predicted_ids=ids[winner].tolist(), margin=margin.tolist())
        result[name] = dict(n=int(warm.sum()), observed=int(valid.sum()),
            identical_zone_inputs=int(np.sum(onset_identical)), n_including_first=len(keys),
            unique_count_rasters=len(np.unique(raw,axis=0)), tick_counts=support_by_tick,
            winner_counts=post_cells, cases=per_case)
        print(name, [(case, row["correct"], row["changed_from_candidate"],round(row["median_margin"],4))
                     for case,row in per_case.items()])
    output = dict(keys=keys, targets=ids[target].tolist(), conditions=result)
    (path.parent / "intervention_audit.json").write_text(json.dumps(output, allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
