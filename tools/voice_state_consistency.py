"""Laboratory projector objective. Repeatability is not another target observation."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from rescore_population_credit import load, require, select


def consistency_gram(cold, warm):
    import torch
    if (cold.shape != warm.shape or cold.ndim != 2 or not cold.numel()
            or cold.device != warm.device or any(
                not v.is_floating_point() or not v.isfinite().all() or not v.any(dim=1).all()
                for v in (cold, warm))):
        raise ValueError("Expected paired finite, nonempty real evidence")
    d = cold.detach().double() - warm.detach().double()
    penalty = d.T @ d
    if not torch.isfinite(penalty).all():
        raise ValueError("Invalid consistency statistic")
    return penalty


def matched_controls(targets):
    """Cyclic derangement within each TRAIN target. No change in labels or examples."""
    groups = {}
    for i, t in enumerate(targets):
        groups.setdefault(t, []).append(i)
    order = list(range(len(targets)))
    for group in groups.values():
        require(len(group)>1, "Singleton control group")
        for a,b in zip(group,group[1:]+group[:1],strict=True):
            order[a] = b
    return order


def fit(folder, data, loop):
    import torch
    import numpy as np
    from ziwago.cognition.language.local_projector import LocalProjector
    seed = data["cfg"]["seed"]
    stream = f"live{seed}_r1"
    cold = select(load(folder, stream), "onset", arm="train")
    warm = select(load(folder, f"fit{seed}"), "observation")
    prior = torch.load(folder / f"fit{seed}.pt", map_location="cpu", weights_only=True)
    require(torch.equal(prior["weights"]["frozen"], data["W"]), "Wrong base W")
    train = [r for r in voice.read(Path(__file__).with_name("voice_role_crossed.json"))
             if r["split"]=="train"]
    require(len(train)==len(warm)==len(cold)==len(prior["train"])==16, "Incomplete TRAIN evidence")
    xs = []
    for i, (a,b,t) in enumerate(zip(cold,warm,train,strict=True)):
        require(a["prompt"] == b["prompt"] == t["prompt"] and a["coverage"] and b["coverage"]
                and a["target"] == b["target"] == prior["targets"][i], "Unpaired prompt")
        with np.load(folder / stream / f"train_ref_{a['index']}.npz") as f:
            xs.append(torch.from_numpy(f["x"]))
        for v,r in ((xs[-1],a),(prior["train"][i],b)):
            torch.testing.assert_close(v @ data["W"], torch.tensor(r["address"]["scores"]))
    x,y = torch.stack(xs), prior["train"]
    targets = prior["targets"]
    order = matched_controls(targets)
    weights = {}
    for arm,other in (("original",None), ("paired",y), ("same_label",y[order])):
        learner = LocalProjector.resume(loop, data["statistics"])
        if other is not None:
            learner.gram.add_(consistency_gram(x,other))
        learner.commit(loop)
        w = loop.w_projector.clone()
        if arm=="original":
            torch.testing.assert_close(w, data["W"])
            w = data["W"].clone()
        weights[arm] = w
        def hits(v):
            return sum(data["ids"][i]==t for i,t in zip((v@w).argmax(1).tolist(),targets,strict=True))
        voice.record(stage="fit", arm=arm, seed=seed, W=voice.fingerprint(w),
                     delta=float((w-data["W"]).norm()), first_cold=hits(x),first_warm=hits(y),
                     disagreement=float(((x-y)@w).norm()), n=len(x), order=order if arm=="same_label" else None)
    loop.w_projector.copy_(data["W"])
    return weights


def main(profile, folder):
    voice.verify_limiter()
    sys.path.insert(0, str(voice.ROOT))
    import torch
    from probe_voice_credit import instrument
    from probe_voice_role_fork import marker
    torch.set_grad_enabled(False)
    data = torch.load(profile,map_location="cpu",weights_only=True)
    cfg = data["cfg"]
    seed = cfg["seed"]
    core = voice.build(cfg)
    voice.restore(core, data, "native")
    start = marker(core)
    loop = core.spiking_language_loop
    weights = fit(folder,data,loop)
    with (folder/f"consistency{seed}.pt").open("xb") as f:
        torch.save(dict(weights=weights,ids=data["ids"],cfg=cfg),f)

    # Freeze all candidates before consulting the counterfactual and held-out traces.
    previous = select(load(folder, f"fork{seed}"), "fork")
    require(len(previous)==32, "Incomplete control")
    for arm,w in weights.items():
        for row in previous:
            for side in ("source","donor"):
                r=row[side]
                value=torch.tensor(r["x"])
                torch.testing.assert_close(value @ data["W"],torch.tensor(r["address"]["scores"]))
                scores=value @ w
                voice.record(stage="fixed", arm=arm, condition=row["condition"], index=row["index"],
                             side=side, target=r["target"], ids=data["ids"], scores=scores.tolist())
        if arm=="original":
            continue  # these exact trajectories were already measured
        loop.w_projector.copy_(w)
        for condition in dict.fromkeys(r["condition"] for r in previous):
            with core.evaluation_context():
                for row in (r for r in previous if r["condition"]==condition):
                    original=row["source"]
                    taps=[]
                    with instrument(core,None,taps):
                        free=voice.generate(core,original["prompt"],cfg,8,continuous=True)
                    (info,_,_,_),=taps
                    gold=core.encode_text(original["expected"])+[core.eos_token_id]
                    require(info["coverage"] and free["ids"][0]==info["address"]["winner"],
                            "No fresh decision")
                    voice.record(stage="generation", arm=arm, condition=condition, index=row["index"],
                                 expected=original["expected"], target=gold[0], full=free["ids"]==gold,
                                 first=free["ids"][0]==gold[0], **info, **free)
            require(marker(core)==start and torch.equal(loop.w_projector,w), "Stream leaked")
    loop.w_projector.copy_(data["W"])
    require(voice.frozen(core)==data["frozen"] and all(
            torch.equal(getattr(core.dendritic_plateau_readout,k),data["memory"][k]) for k in voice.BANK),
            "Changed parent")
    voice.record(stage="checked",seed=seed, parent=start, projector=voice.fingerprint(loop.w_projector))


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
