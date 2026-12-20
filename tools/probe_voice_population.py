"""First-event replay with paired layer-preserving interventions, under limited_run."""
import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
import inspect
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from probe_voice_roles import first
from probe_voice_delivery import parent_id


def rotate_layers(x, layers):
    y = x.clone()
    for sl in layers.values():
        u = x[..., sl]
        y[..., sl] = u.roll(u.shape[-1] // 2, -1)
    return y


def firing_summary(history):
    amounts = {}
    events = []
    for t, frame in enumerate(history):
        for key in ("ff", "tree", "bg", "noise", "basal"):
            amounts[key] = frame[key] + amounts.get(key, 0)
        for j in frame["spikes"].nonzero().flatten().tolist():
            if bool(frame["down"][j]):
                raise AssertionError("Down-latched neuron spiked")
            events.append(dict(tick=t, cell=j, margin=float(frame["margin"][j]),
                **{k+"_rank": 1 + int((a > a[j]).sum()) for k,a in amounts.items()},
                **{k:float(a[j]) for k,a in amounts.items()}))
    return events


@contextmanager
def observe(core, mode):
    import torch
    cols = list(core.moe_cortex.columns)
    cids = {id(c):i for i,c in enumerate(cols)}
    pids = {id(c.pyr):i for i,c in enumerate(cols)}
    col_code = inspect.unwrap(type(cols[0]).step).__code__
    pool = type(cols[0].pyr)
    originals = [c.pyr.step for c in cols]  # preserve evaluation's read-only wrappers
    poisson, normal = torch.poisson, torch.randn_like
    pool_code = inspect.unwrap(pool.step).__code__
    log, pending, counts = [[] for _ in cols], {}, Counter()

    def alter(x, i, name):
        counts[name] += 1
        if mode != name:
            return x
        y = rotate_layers(x, cols[i].layer_slices)
        counts["changed"] += int(not torch.equal(x,y))
        return y

    def background(*args, **kw):
        x = poisson(*args, **kw)
        f = sys._getframe(1)
        if f.f_code is col_code:
            i = cids.get(id(f.f_locals["self"]))
            if i is not None:
                pending[i] = f.f_locals["g_ampa"].clone()
                return alter(x, i, "poisson")
        return x

    def innovation(*args, **kw):
        x = normal(*args, **kw)
        f = sys._getframe(1)
        if f.f_code is pool_code:
            i = pids.get(id(f.f_locals["self"]))
            if i is not None:
                return alter(x, i, "ou")
        return x

    def neuron(*args, _i, **kw):
        i = _i
        pyr = cols[i].pyr
        f = sys._getframe(1)
        if f.f_code is not col_code:
            return originals[i](*args,**kw)
        local = f.f_locals
        prior = pyr.refr > 0
        out = originals[i](*args, **kw)
        down = (pyr.down_phase_mask if getattr(pyr,"enable_elif_metabolic_gate",False)
                else torch.zeros_like(out.s, dtype=torch.bool))
        signals = dict(ff=pending.pop(i), tree=local["g_tree"], bg=local["bg_events"],
                       noise=pyr.noise, basal=args[0], margin=out.v_s_pre_reset-out.theta_eff,
                       spikes=out.s.bool(), down=down, prior=prior)
        log[i].append({k:v.detach().flatten().clone() for k,v in signals.items()})
        return out

    loop = core.spiking_language_loop
    from functools import partial
    with ExitStack() as stack, patch.object(torch,"poisson",background), \
         patch.object(torch,"randn_like",innovation), \
         patch.object(loop,"stop_on_zonal_event",mode!="window"):
        for i,col in enumerate(cols):
            stack.enter_context(patch.object(col.pyr,"step",partial(neuron,_i=i)))
        yield log, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=["base","poisson","ou","window"],
                        choices=["base","poisson","ou","window"])
    args = parser.parse_args()
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    torch.set_grad_enabled(False)
    data = torch.load(args.model,map_location="cpu",weights_only=True)
    cfg = data["cfg"]
    rows = voice.read(Path(__file__).with_name("voice_role_crossed.json"))
    archive = [json.loads(l)["first"] for l in args.model.with_suffix(".log").read_text(
        encoding="utf-8").splitlines() if l.startswith('{"stage": "free"')]
    if len(archive) != len(rows):
        raise ValueError("Incomplete reference")
    core = voice.build(cfg)
    voice.restore(core,data,"native")
    cols = core.moe_cortex.columns
    parent = parent_id(core)
    args.out.mkdir(exist_ok=False)
    voice.record(stage="spec",cfg=cfg,parent=parent,model=str(args.model),
                 stochastic=[bool(c.pyr.cfg.stochastic) for c in cols],
                 layers=[{k:[s.start,s.stop] for k,s in c.layer_slices.items()} for c in cols])
    for j,row in enumerate(rows):
        if row["split"]!="heldout":
            continue
        baseline = None
        for arm in args.arms:
            if arm=="ou" and not any(c.pyr.cfg.stochastic for c in cols):
                continue
            with core.evaluation_context(), observe(core,arm) as (log,counts):
                result, state = first(core,row,cfg)
            if parent_id(core)!=parent:
                raise RuntimeError("Parent changed")
            if arm=="base":
                if result["hashes"]!=archive[j]["hashes"]:
                    raise ValueError("Reference diverged: "+str([k for k,v in result["hashes"].items()
                                      if v!=archive[j]["hashes"].get(k)]))
                baseline=state
            if arm=="window" and baseline is not None:
                for k in ("ff","raster","source","mesh"):
                    if not torch.equal(state[k][:len(baseline[k])],baseline[k]):
                        raise ValueError("Changed first interval "+k)
            if not all(log) or counts["poisson"]!=sum(map(len,log)):
                raise RuntimeError(f"Broken tap {counts} {list(map(len,log))}")
            n=len(result["ticks"])
            cells=[firing_summary(h) for h in log]
            for i,h in enumerate(log):
                raster=torch.stack([r["spikes"] for r in h[-n:]])
                if not torch.equal(raster,state["raster"][:,i].reshape(n,-1).bool()):
                    raise ValueError("Cortical output and SLL packets differ")
            with (args.out/f"{j:03d}_{arm}.npz").open("xb") as f:
                np.savez_compressed(f,**{k:torch.stack([torch.stack([r[k] for r in h])
                    for h in log]).numpy() for k in log[0][0]})
            voice.record(stage="population",index=j,arm=arm,prompt=row["prompt"],counts=dict(counts),
                pre=[len(h)-n for h in log], cells=cells, first=result)
    if voice.frozen(core)!=data["frozen"] or not torch.equal(core.spiking_language_loop.w_projector,data["W"]):
        raise RuntimeError("Weights changed")
    voice.record(stage="checked",parent=parent,frozen=data["frozen"],projector=voice.fingerprint(data["W"]))


if __name__=="__main__":
    main()
