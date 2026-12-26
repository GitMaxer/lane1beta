"""Grow a previously fitted detail profile. Keep the two question views atomic."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
import sys
from pathlib import Path
sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from voice_active import collect,learn,save
from voice_detail_growth_data import lessons,evaluation,NEW_OBJECTS,EVENTS
from voice_active_eval import rollout
from voice_selective_fit import read
from rescore_population_credit import require
from probe_voice_role_fork import marker


def extend(d,n,core,base):
    import torch
    loop=core.spiking_language_loop
    rows=list(lessons())
    examples=[]
    for i in range(0,len(rows),2):
        pairs=rows[i:i+2]
        names=tuple(answer.split()[0] for _,answer in pairs)
        examples.append((f"attribute_expansion_{i//2}",names,pairs))
    new=[core.encode_text(" "+word) for word in NEW_OBJECTS]
    require(all(len(t)==1 for t in new) and len(set(sum(new,[]))-set(base["ids"]))==4,
            "Expected four atomic novel pieces")
    loop.ensure_tokens(sum(new,[]))
    old=len(base["ids"])
    require(loop.token_ids==base["ids"]+sum(new,[]) and torch.equal(loop.w_projector[:,:old],base["W"]),
            "Growth remapped the base")
    loop.w_projector[:,old:].zero_()
    staged=dict(base,ids=list(loop.token_ids),W=loop.w_projector.clone())
    voice.record(stage="expand",base=voice.fingerprint(base["W"]),cfg=base["cfg"],
                 ids=staged["ids"],words=[core.decode_tokens([t]) for t in staged["ids"]])
    events=collect(core,base["cfg"],"extension",d,n,examples=examples)
    profile,before,after=learn(staged,events)
    require(torch.equal(staged["W"],loop.w_projector) and voice.frozen(core)==base["frozen"],
            "Unexpected change during teaching")
    gain=int(profile["statistics"]["counts"].sum()-base["statistics"]["counts"].sum())
    require(gain==sum(len(e["flags"]) for e in events if all(e["observed"])),"Partial commit")
    save(d,"grown",n,profile,before,after)
    return read(d,"grown",n)


def evaluate(core,data,arm):
    import torch
    from ziwago.cognition.language.experience import ActiveExperience
    from ziwago.cognition.language.local_projector import LocalProjector
    loop=core.spiking_language_loop
    voice.restore(core,data,"native")
    LocalProjector.resume(loop,data["statistics"]).commit(loop)
    require(torch.equal(loop.w_projector,data["W"]),"Statistics do not reconstruct W")
    ledger=ActiveExperience.from_state(data["experience"])
    for a,b,*_ in EVENTS:
        pair=core.encode_text(a)+core.encode_text(b)
        require(ledger.unobserved([pair])==[pair],"Training overlap")
    parent=marker(core)
    for group,rows in evaluation():
        with core.evaluation_context():
            for i,(prompt,answer) in enumerate(rows):
                result,steps=rollout(core,data["cfg"],prompt,10)
                target=core.encode_text(answer)+[core.eos_token_id]
                novel=answer.split()[3] in NEW_OBJECTS
                missing=set(target)-set(data["ids"])
                require(len(target)==9 and len(missing)==int(arm=="direct" and novel),
                        "Target support mismatch")
                x=torch.stack([s.pop("x") for s in steps])
                voice.record(stage="free",arm=arm,group=group,index=i,expected=answer,gold=target,
                             novel=novel,unavailable=sorted(missing),exact=result["ids"]==target,
                             reads=x[:,516:].reshape(len(x),3,64).norm(dim=2).tolist(),
                             detail=steps,**result)
        require(marker(core)==parent and torch.equal(loop.w_projector,data["W"]) and
                voice.frozen(core)==data["frozen"] and not loop.detail_trace.any(),"State drift")


def run(d,n):
    import numpy as np
    np.random.seed(n)
    base=read(d,"direct",n)
    core=voice.build(base["cfg"])
    evaluate(core,base,"direct")
    grown=extend(d,n,core,base)
    evaluate(core,grown,"grown")
    voice.record(stage="checked",seed=n,arm="grown")


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    run(Path(sys.argv[1]),int(sys.argv[2]))
