"""Free autoregressive trajectories on previous prompts and new event phrasings."""
from pathlib import Path
import sys
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from rescore_population_credit import load, require, select
from probe_voice_role_fork import marker


def heldout(events, seen):
    """Two questions per statement, alternating which participant comes first."""
    require(len(events)==len({e["event"] for e in events})==12,"Unpaired test items")
    result=[]
    for i,r in enumerate(events):
        name=r["object"]
        a,b=r["giver"],r["receiver"]
        event=r["event"]
        form=r["form"]
        literal={"direct":f"{a} gave {b} a {name}.","inverse":f"{b} received a {name} from {a}."}
        require(a!=b and event.endswith(literal[form]), "Conflicting event labels")
        require(not any(p.startswith(event) for p in seen), "Held-out overlap")
        for verb,who in (("gave",a),("received",b))[::(-1 if i%2 else 1)]:
            result.append(dict(prompt=f"{event} Who {verb} the {name}?",expected=who+".",
                               form=form,role=verb,event=i))
    require(len(set(r["prompt"] for r in result))==24,"Duplicate prompt")
    return result


def free(core, cfg, row):
    import torch
    from ziwago.cognition.language.cell_binding import bind_voltage
    loop=core.spiking_language_loop
    real=loop.step
    starts=[]
    def capture(*args,**kwargs):
        cortex = core.moe_cortex
        trace = getattr(cortex,"_query_integration",None)
        scores,out=real(*args,**kwargs)
        if not starts:
            require(out.language_onset and loop.last_spike_nonzero,"Missing first spike")
            frames=out.zone_event_frames
            x=loop.last_features
            torch.testing.assert_close(x@loop.w_projector,scores)
            sample=dict(scores=scores.tolist(),raster=voice.fingerprint(torch.stack(
                [f.spikes_by_zone for f in frames])),feature=voice.fingerprint(x),
                unchanged=voice.fingerprint(x[:384],x[512:]))
            if cfg.get("onset_code","").startswith("voltage-"):
                kind=cfg["onset_code"].split("-")[1]
                require(bool(trace) and cortex._query_integration is None,"Missing integration scope")
                for control in ("intact","current","past","rotate"):
                    code=bind_voltage(frames,representation=kind,history=control)
                    if control=="intact":
                        require(torch.equal(x[384:512],code),"Live code drift")
                    else:
                        v=x.clone()
                        v[384:512]=code
                        sample[control]=(v@loop.w_projector).tolist()
                sample["coverage"]=bool(x[384:512].count_nonzero())
            starts.append(sample)
        else:
            require(not out.language_onset and trace is None,"Repeated onset")
        return scores,out
    with patch.object(loop,"step",capture):
        result=voice.generate(core,row["prompt"],cfg,8,continuous=True)
    (start,)=starts
    logits=start["scores"]
    require(result["ids"][0]==loop.token_ids[logits.index(max(logits))],"Unexpected token choice")
    expected=core.encode_text(row["expected"])+[core.eos_token_id]
    require(len(expected)==3 and set(expected)<=set(loop.token_ids),"Out of vocabulary")
    return dict(**result,**start,expected=row["expected"],target=expected[0],exact=result["ids"]==expected)


def main(folder,n,arm,*,rephrase=False):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    np.random.seed(n)
    base=folder.parent/"voice_dynamic_binding"/f"bound{n}.pt"
    path=base if arm=="original" else folder/f"{arm}{n}.pt"
    data=torch.load(path,map_location="cpu",weights_only=True)
    cfg=data["cfg"]
    require(cfg["seed"]==n,"Seed mismatch")
    core=voice.build(cfg)
    voice.restore(core,data,"native")
    reference=select(load(folder.parent/"voice_population_credit",f"fork{n}"),"fork")
    observed=select(load(folder,f"record{n}"),"onset")
    fresh=heldout(voice.read(Path(__file__).with_name("voice_trace_holdout.json")),
                  {r["prompt"] for r in observed})
    parent=marker(core)
    voice.record(stage="spec",arm=arm,seed=n,config=cfg,ids=data["ids"],parent=parent,
                 projector=voice.fingerprint(data["W"]))
    schedules={}
    if arm!="original" and not rephrase:
        for r in reference:
            schedules.setdefault(r["condition"],[]).append(r["source"])
    if rephrase:
        for item in fresh:
            item["prompt"]=item["prompt"].replace("Who gave the ", "Who handed over the ").replace(
                "Who received the ", "Who got the ")
        require(all("Who gave the " not in r["prompt"] and "Who received the " not in r["prompt"]
                    for r in fresh),"Incomplete question intervention")
    for i in range(3):
        schedules[f"fresh_{i}"]=fresh[i*8:i*8+8]
    for group,rows in schedules.items():
        with core.evaluation_context():
            require(marker(core)==parent,"Initial state changed")
            for i,r in enumerate(rows):
                result=free(core,cfg,r)
                if i==0 and not group.startswith("fresh"):
                    x=torch.tensor(r["x"])
                    require(result["raster"]==r["raster"],"Upstream raster drift")
                    if cfg.get("onset_code")!="aligned-product":
                        require(result["unchanged"]==voice.fingerprint(x[:384],x[512:]),"Leak outside block")
                voice.record(stage="free",condition=group,index=i,arm=arm,seed=n,**result)
        require(marker(core)==parent and getattr(core.moe_cortex,"_query_integration",None) is None
                and voice.frozen(core)==data["frozen"]
                and torch.equal(core.spiking_language_loop.w_projector,data["W"])
                and all(torch.equal(getattr(core.dendritic_plateau_readout,k),data["memory"][k])
                        for k in voice.BANK),"Unexpected persistent mutation")
    voice.record(stage="checked",seed=n,arm=arm,parent=parent)


if __name__=="__main__":
    if sys.argv[4:] not in ([],["--rephrase"]):
        raise SystemExit("Expected folder seed arm [--rephrase]")
    main(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],rephrase=sys.argv[4:]==["--rephrase"])
