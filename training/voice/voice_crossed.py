"""Cross the surface order of Jack/Rose in additional verified lessons.

The control has the same new nouns, participants, roles and answers. Only
the rendering of the premise changes. No change to inference or role basis.
"""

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
from voice_selective_data import NAMES,lexical_lessons,relation
from probe_voice_role_fork import marker
from rescore_population_credit import load,require,select


def first_in_sentence(prompt,a,b):
    premise=prompt.partition(".")[0].split()
    return premise.index(a)<premise.index(b)


def orders():
    """Find identities that never change mention position in the lessons."""
    source=list(lexical_lessons())
    seen={name:set() for name in NAMES}
    for _,(a,b),items in source:
        first=first_in_sentence(items[0][0],a,b)
        seen[a].add(first)
        seen[b].add(not first)
    return {k:next(iter(v)) for k,v in seen.items() if len(v)==1}


def additional(crossed):
    # Restrict the intervention to vocabulary entries added in this phase.
    targets=set(orders()).intersection(NAMES[-2:])
    for uid,people,items in lexical_lessons():
        if not targets.intersection(people):
            continue
        a,b=people
        premise=items[0][0]
        inverse=not first_in_sentence(premise,a,b)
        when=premise.split()[0]
        loan=" lent " in items[0][1]
        noun={"Today":"sock","Yesterday":"bowl"}[when]
        pair=relation(NAMES.index(a),NAMES.index(b),noun,loan,inverse^crossed,when)
        require([v[1] for v in pair]==[v[1] for v in items],"Changed answers")
        yield ("cross_" if crossed else "same_")+uid,people,pair


def main(d,n):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    np.random.seed(n)
    base=read(d,"axis",n)
    cfg=base["cfg"]
    spec,=select(load(d,"fit_axis_verified"),"commit",seed=n)
    require(spec["projector"]==voice.fingerprint(base["W"]) and cfg["seed"]==n,"Axis drift")
    core=voice.build(cfg)
    voice.restore(core,base,"native")
    start=marker(core)
    voice.record(stage="spec",seed=n,source=spec["projector"],parent=start,
                 first_only=orders(),scope=NAMES[-2:],ids=base["ids"])
    groups={key:collect(core,cfg,key,d,n,examples=additional(key=="cross"))
            for key in ("same","cross")}
    require(len(groups["cross"])==len(groups["same"])>0,"Inconsistent source")
    for a,b in zip(groups["cross"],groups["same"],strict=True):
        require(a["pair"]==b["pair"] and a["targets"]==b["targets"],"Unequal labels")
    keep=[]
    for i in range(0,len(groups["cross"]),2):
        if all(all(e["observed"]) for batch in groups.values() for e in batch[i:i+2]):
            keep.extend((i,i+1))
    voice.record(stage="support",matched=keep,total=len(groups["same"]))
    require(keep,"No complete matched lesson")
    counts=[]
    for key,batch in groups.items():
        p,before,after=learn(base,[batch[i] for i in keep])
        save(d,key,n,p,before,after)
        counts.append(p["statistics"]["counts"].tolist())
    require(counts[0]==counts[1] and start==marker(core) and
            torch.equal(base["W"],core.spiking_language_loop.w_projector)
            and voice.frozen(core)==base["frozen"] and all(
            torch.equal(getattr(core.dendritic_plateau_readout,k),base["memory"][k])
            for k in voice.BANK),"Unmatched exposure or parent drift")
    voice.record(stage="checked",seed=n,parent=start)


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]))
