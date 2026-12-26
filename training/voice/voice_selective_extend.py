"""Cross two verbs and ten participants, with identical teacher events per arm."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
from pathlib import Path
import sys
sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from voice_active import collect,learn,save
from voice_selective_fit import read
from voice_selective_data import NAMES,lexical_lessons
from rescore_population_credit import load,require,select
from probe_voice_role_fork import marker


def main(d,n):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    from ziwago.cognition.language.experience import ActiveExperience
    from ziwago.cognition.language.local_projector import LocalProjector
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    np.random.seed(n)
    data=read(d,"selective",n)
    cfg=data["cfg"]
    spec,=select(load(d,"project"),"commit",seed=n)
    require(spec["projector"]==voice.fingerprint(data["W"]) and cfg["seed"]==n,"Wrong source")
    core=voice.build(cfg)
    voice.restore(core,data,"native")
    loop=core.spiking_language_loop
    people=[]
    for person in NAMES:
        token,=core.encode_text(person)
        people.append(token)
    journal=ActiveExperience.from_state(data["experience"]).extended(people)
    examples=list(lexical_lessons())
    targets=[core.encode_text(label) for _,_,pairs in examples for _,label in pairs]
    require(all(len(row)==6 for row in targets),"Expected atomic answer words")
    loop.ensure_tokens([v for row in targets for v in row])
    require(len(loop.token_ids)==19 and loop.token_ids[:15]==data["ids"]
            and torch.equal(loop.w_projector[:,:15],data["W"]),"Invalid lexical expansion")
    initial=marker(core)
    fork=dict(data,ids=list(loop.token_ids),W=loop.w_projector.clone(),experience=journal.state_dict())
    voice.record(stage="spec",seed=n,ids=fork["ids"],cfg=cfg,people=people,parent=initial,
                 source=spec["projector"],before=journal.stats(),lessons=len(examples))
    events=collect(core,cfg,"growth",d,n,examples=examples)
    # Both action variants must be available. A silent token invalidates
    # the whole matched pair of episodes, not just its individual label.
    accepted=[]
    skipped=[]
    for i in range(0,len(events),2):
        chunk=events[i:i+2]
        require(len(chunk)==2 and chunk[0]["pair"]==chunk[1]["pair"],"Wrong grouping")
        if all(all(e["observed"]) for e in chunk):
            accepted.extend(chunk)
        else:
            skipped.extend(e["uid"] for e in chunk)
    voice.record(stage="support",accepted=[e["uid"] for e in accepted],skipped=skipped)
    results={}
    for arm in ("growing","plain"):
        base=fork if arm=="growing" else dict(fork,statistics={
            k:v for k,v in fork["statistics"].items() if k!="retention"})
        p,before,after=learn(base,accepted)
        save(d,arm,n,p,before,after)
        results[arm]=p
        restored=LocalProjector.resume(loop,read(d,arm,n)["statistics"])
        restored.commit(loop)
        require(torch.equal(loop.w_projector,p["W"]),"Unstable commit after restore")
        voice.record(stage="constraint",arm=arm,details=getattr(restored,"last_retention",None))
        loop.w_projector.copy_(fork["W"])
    require(all(torch.equal(results["growing"]["statistics"][k],results["plain"]["statistics"][k])
                for k in ("gram","counts","cross")),"Unpaired training")
    require(marker(core)==initial and torch.equal(loop.w_projector,fork["W"]) and
            voice.frozen(core)==data["frozen"] and all(
            torch.equal(getattr(core.dendritic_plateau_readout,k),data["memory"][k])
            for k in voice.BANK),"Unrecovered state")
    voice.record(stage="checked",seed=n,parent=initial)


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]))
