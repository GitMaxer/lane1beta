"""Event-locked transition audit on archived physical TRAIN traces only."""
from pathlib import Path
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_voice_trace import collect, norm, transfer, np


def recurrence(u, keys, e, *, memory):
    history = np.zeros_like(u[0])
    rows = []
    for current, (_, pos, _) in zip(u, keys, strict=True):
        prior = history if pos and memory else np.zeros_like(current)
        cross = norm((np.concatenate((current, prior)) @ e)**2)
        history = norm(current + np.roll(prior, 1)) if current.any() else np.zeros_like(current)
        rows.append(np.concatenate((current, history, cross)))
    return np.stack(rows)


def codes(path, name, e, t):
    keys, support, x = collect(path, name, e)
    post = []
    for p in sorted(path.glob(name + "_*.npz")):
        with np.load(p, allow_pickle=False) as r:
            active = (r["source"] >= 0).any(-1)
            activity = r["activity"] * active[:, None]
            size = len(active)
            bins = np.stack([activity[i*size//4:((i+1)*size+3)//4].mean(0) for i in range(4)])
            post.append(bins.mean(0) @ e @ t)
    post = np.stack(post)
    rates = x["decoder"][:, -4:]
    u = x["ff_coincidence"]
    live = recurrence(u,keys,e,memory=True)
    no_history = recurrence(u,keys,e,memory=False)
    return keys, support, {
        "no_history":np.column_stack((no_history,post,rates)),
        "grounded_history":np.column_stack((live,post,rates)),
        "unlatched_oracle":recurrence(x["ff_oracle"],keys,e,memory=True),
        "history_only":live,
        "unit_post":np.column_stack((live,norm(post),rates)),
    }


def main(path):
    with np.load(path / "frozen.npz") as f:
        e,t,ids = f["E"], f["T"], f["ids"]
    keys, support, x = codes(path, "independent",e,t)
    if not support.all():
        raise ValueError("Incomplete independent trajectory")
    target = np.array([k[-1] for k in keys])
    summary = {}
    for name in ("forward","reverse"):
        k, observed, h = codes(path,name,e,t)
        if k != keys:
            raise ValueError("Mismatched positions")
        exclude = np.array([i==keys[0 if name=="forward" else -1][0] for i,_,_ in keys])
        result = {key:transfer(v, h[key],observed,target,len(ids),exclude) for key,v in x.items()}
        summary[name] = result
        print(name,[(k,v["correct"],v["n"],[keys[i][:2] for i,r in enumerate(v["per_row_rank"]) if r!=1]) for k,v in result.items()])
    (path.parent / "transition_audit.json").write_text(json.dumps(dict(keys=keys,conditions=summary),
        allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
