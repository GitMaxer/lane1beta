"""Cross the pair-support graph at fixed exposure, without changing speech inputs or CA3."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import sys
sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from rescore_population_credit import load, require, select
from probe_voice_role_fork import marker

MATCHINGS = {"ab_cd":(("Alice","Bob"),("Carol","David")),
             "ad_bc":(("Alice","David"),("Bob","Carol")),
             "ac_bd":(("Alice","Carol"),("Bob","David"))}


def lessons(edges):
    for p,q in edges:
        for a,b in [(p,q),(q,p)]:
            for verb,who in [("gave",a),("received",b)]:
                yield f"Today {a} gave {b} a map. Who {verb} the map?", who+"."


def observe(core, cfg, text):
    import torch
    loop=core.spiking_language_loop
    real=loop.step
    seen=[]
    def intercept(*args,**kw):
        scores,out=real(*args,**kw)
        require(out.language_onset,"Repeated onset")
        x=loop.last_features.clone()
        if loop.last_spike_nonzero:
            torch.testing.assert_close(x@loop.w_projector,scores)
        seen.append((x if loop.last_spike_nonzero and x[:64].count_nonzero() else None,
                     list(loop.last_mesh_vector_tick_ids)))
        return scores,out
    with patch.object(loop,"step",intercept):
        voice.generate(core,text,cfg,1)
    (event,)=seen
    return event


def main(folder,n):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    from ziwago.cognition.language.local_projector import LocalProjector
    from ziwago.cognition.language.role_product import role_product
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    np.random.seed(n)
    profile=torch.load(folder/f"joint{n}.pt",map_location="cpu",weights_only=True)
    ready=torch.load(folder/f"separate{n}.pt",map_location="cpu",weights_only=True)
    cfg=profile["cfg"]
    require(n==cfg["seed"] and torch.equal(profile["W"],ready["W"]),"Invalid baseline")
    core=voice.build(cfg)
    voice.restore(core,profile,"native")
    start=marker(core)
    ids=profile["ids"]
    baseline=profile["W"]
    records=select(load(folder,f"record{n}"),"onset")
    vocabulary={name:core.encode_text(name)[0] for name in ("Alice","Bob","Carol","David")}
    require(len(set(vocabulary.values()))==4 and set(vocabulary.values())<=set(ids),"Invalid vocabulary")
    rank_rows=[]
    def membership(a,b):
        return [float(name in (a,b)) for name in vocabulary]
    cold=[r for r in records if r["tag"].startswith("cold_")]
    for r in cold:
        words=r["prompt"].split()
        rank_rows.append(membership(words[1],words[3]))
    require(len(rank_rows)==16,"Missing prior support")
    rank=lambda a:int(torch.linalg.matrix_rank(torch.tensor(a,dtype=torch.float64)))
    voice.record(stage="spec",seed=n,ids=ids,names=vocabulary,projector=voice.fingerprint(baseline),
                 base_rank=rank(rank_rows),columns=list(vocabulary),previous=rank_rows,
                 correction=voice.fingerprint(ready["event_correction"]),parent=start)
    samples={}
    for arm,edges in MATCHINGS.items():
        trial=[]
        for prompt,answer in lessons(edges):
            require(all(prompt!=r["prompt"] for r in records),"Repeated teaching or test item")
            x,ticks=observe(core,cfg,prompt)
            require(marker(core)==start,"Non-transactional observation")
            target=core.encode_text(answer)
            require(len(target)==2 and target[0] in ids,"Unexpected answer")
            if x is not None:
                trial.append((x,target[0]))
            voice.record(stage="lesson",arm=arm,prompt=prompt,answer=answer,target=target[0],
                         ticks=ticks,x=None if x is None else x.tolist())
        samples[arm]=trial
    require(all(len(s)==8 for s in samples.values()),"Unequal exposure due to missing event")
    weights={"joint":baseline}
    def fit(arm, trial):
        loop=SimpleNamespace(token_ids=ids,d_features=baseline.shape[0],w_projector=baseline.clone(),
                             last_spike_nonzero=True)
        local=LocalProjector.resume(loop,profile["statistics"])
        for x,t in trial:
            loop.last_features=x
            require(local.observe(loop,t),"Missing event")
        local.commit(loop)
        w=loop.w_projector
        weights[arm]=w
        voice.record(stage="fitted",arm=arm,counts=local.counts.tolist(),projector=voice.fingerprint(w),
                     delta=float((w-baseline).norm()))
        return w
    for arm,trial in samples.items():
        w=fit(arm,trial)
        result=dict(ready,W=w)
        with (folder/f"{arm}{n}.pt").open("xb") as file:
            torch.save(result,file)
        voice.record(stage="coverage",arm=arm,rank=rank(rank_rows+[membership(*p) for p in MATCHINGS[arm]]))
    # Cross-edge controls test the other, still-unseen, pair only.
    for arm,trial in (("ac_only",samples["ac_bd"][:4]),("bd_only",samples["ac_bd"][4:])):
        fit(arm,trial)
    for r in records:
        if not r["tag"].startswith(("source_","donor_")):
            continue
        x=torch.load(folder/f"frames{n}"/(r["tag"]+".pt"),map_location="cpu",weights_only=True)["x"]
        require(voice.fingerprint(x)==r["feature"],"Archive mismatch")
        x[384:512]=role_product(x[:64],profile["role_basis"])
        voice.record(stage="onset",tag=r["tag"],text=r["prompt"],target=r["target"],
                     anchor=voice.fingerprint(x),scores={k:(x@w).tolist() for k,w in weights.items()})
    require(marker(core)==start and voice.frozen(core)==profile["frozen"]
            and torch.equal(core.spiking_language_loop.w_projector,baseline)
            and all(torch.equal(getattr(core.dendritic_plateau_readout,k),profile["memory"][k])
                    for k in voice.BANK),"Persistent mutation")
    voice.record(stage="checked",seed=n,parent=start)


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]))
