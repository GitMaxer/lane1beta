"""Adapt only an event-space map to paired wordings on TRAIN, without labels."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from rescore_population_credit import load,require,select
from probe_voice_role_fork import marker


def alternative(prompt):
    # Corpus construction only. The running model receives the literal BPE.
    if "Who received the " in prompt:
        return prompt.replace("Who received the ","Who got the ")
    if "Who gave the " in prompt:
        return prompt.replace("Who gave the ","Who handed over the ")
    raise ValueError("Missing wording pair")


def observe(core,cfg,prompt):
    loop=core.spiking_language_loop
    real=loop.step
    seen=[]
    def capture(*args,**kwargs):
        scores,out=real(*args,**kwargs)
        require(out.language_onset,"Repeated onset")
        u=loop.last_features[:64].detach().clone()
        if not loop.last_spike_nonzero:
            require(not u.count_nonzero(),"Activity leaked into a silent onset")
        seen.append((u if loop.last_spike_nonzero and u.count_nonzero() else None,
                     list(loop.last_mesh_vector_tick_ids)))
        return scores,out
    with patch.object(loop,"step",capture):
        voice.generate(core,prompt,cfg,1)
    (pair,)=seen
    return pair


def main(folder,n,*,resume=False):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    from ziwago.cognition.language.role_product import fit_transport,transport
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop as SLL
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    np.random.seed(n)
    profile=torch.load(folder/f"joint{n}.pt",map_location="cpu",weights_only=True)
    records=select(load(folder,f"record{n}"),"onset")
    training=[r for r in records if r["tag"].startswith("cold_")]
    require(len(training)==16,"Missing calibration observations")
    cfg=profile["cfg"]
    core=voice.build(cfg)
    voice.restore(core,profile,"native")
    start=marker(core)
    canonical=[]
    variants=[]
    reused={}
    if resume:
        import json
        src=(folder/f"align{n}.log").read_text(encoding="utf-8").splitlines()
        events=[json.loads(line) for line in src if line.startswith("{")]
        loaded,=select(events,"loaded")
        require(loaded["projector"]==voice.fingerprint(profile["W"]) and loaded["cfg"]==cfg
                and loaded["frozen"]==profile["frozen"],"Wrong interrupted profile")
        reused={r["key"]:r for r in select(events,"pair")}
    for r in training:
        path=folder/f"frames{n}"/(r["tag"]+".pt")
        x=torch.load(path,map_location="cpu",weights_only=True)["x"]
        require(voice.fingerprint(x)==r["feature"], "Reference activity drift")
        other=alternative(r["prompt"])
        if r["tag"] in reused:
            saved=reused[r["tag"]]
            require(saved["text"]==r["prompt"] and saved["variant"]==other
                    and saved["source"]==x[:64].tolist(),"Invalid restored observation")
            y,ticks=torch.tensor(saved["observed"]),saved["ticks"]
        else:
            if not canonical:
                original,_=observe(core,cfg,r["prompt"])
                require(torch.equal(original,x[:64]),"Canonical source drift")
            y,ticks=observe(core,cfg,other)
        require(marker(core)==start, "Pair comparison changed state")
        if y is None:
            voice.record(stage="missing",key=r["tag"],text=r["prompt"],variant=other,
                         ticks=ticks,reason="no_fresh_afferent")
            continue
        voice.record(stage="pair",key=r["tag"],text=r["prompt"],variant=other,
                     ticks=ticks,source=x[:64].tolist(),observed=y.tolist(),reused=r["tag"] in reused)
        canonical.append(x[:64])
        variants.append(y)
    x,y=torch.stack(canonical),torch.stack(variants)
    ridge=profile["statistics"]["ridge"]
    for label,signal in (("aligned",y),("mispaired",y.roll(1,0))):
        delta=fit_transport(x,signal,ridge)
        residual=float((x.double()@delta).abs().max())
        require(residual<1e-10,"Original span changed")
        reconstructed=torch.stack([transport(u,delta) for u in y])
        params=dict(profile,architecture_id=SLL.ALIGNED_PRODUCT,
                    cfg=dict(cfg,onset_code="aligned-product"),event_correction=delta)
        # W is fixed. Existing statistics refer to the untransformed stream.
        params.pop("statistics")
        with (folder/f"{label}{n}.pt").open("xb") as file:
            torch.save(params,file)
        voice.record(stage="fit",arm=label,hash=voice.fingerprint(delta),ridge=ridge,
                     norm=float(delta.norm()),original_residual=residual,
                     mean_before=float((x*y).sum(1).mean()),
                     mean_after=float((x*reconstructed).sum(1).mean()))
    require(marker(core)==start and voice.frozen(core)==profile["frozen"]
            and torch.equal(core.spiking_language_loop.w_projector,profile["W"]),
            "Unexpected training mutation")
    voice.record(stage="checked",seed=n,parent=start,projector=voice.fingerprint(profile["W"]))


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]),resume=sys.argv[3:]==["--resume"])
