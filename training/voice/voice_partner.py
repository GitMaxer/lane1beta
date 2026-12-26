"""Identify learners tied to a single partner. Teach only the gap on a fork."""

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
from voice_vocabulary import PEOPLE8,SOURCES
from voice_active import collect,learn,save
from voice_curriculum import views
from rescore_population_credit import load,require,select
from probe_voice_role_fork import marker


def study_pairs(key,pairs,people):
    for reverse in (False,True):
        for j,(i,k) in enumerate(pairs):
            a,b=people.index(i),people.index(k)
            if reverse:
                a,b=b,a
            yield f"{key}_{j}_{int(reverse)}",(PEOPLE8[a],PEOPLE8[b]),views(
                a,b,"box",inverse=not reverse,people=PEOPLE8)


def blind():
    # Disjoint even from the first transfer probe on new names.
    rows=[]
    for i,(a,b) in enumerate(((6,3),(7,2),(3,6),(2,7))):
        pair=views(a,b,("lamp","car","shell","phone")[i],inverse=i in (1,2),people=PEOPLE8)
        rows.extend(pair[::-1] if i in (0,3) else pair)
    yield "blind",rows


def main(folder,n):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    from ziwago.cognition.language.experience import ActiveExperience
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    np.random.seed(n)
    grow=load(folder,f"grow{n}")
    spec,=select(grow,"extend")
    key=spec["selected"]
    data=torch.load(folder/f"{key}{n}.pt",map_location="cpu",weights_only=True)
    require(voice.fingerprint(data["W"])==select(grow,"commit",arm=key)[0]["projector"]
            and data["cfg"]["seed"]==n,"Unmatched base")
    core=voice.build(data["cfg"])
    voice.restore(core,data,"native")
    start=marker(core)
    journal=ActiveExperience.from_state(data["experience"])
    ids=spec["people"]
    offers={"repeat":SOURCES["links"],"exchange":((1,6),(2,3),(4,5),(0,7))}
    options={k:[(ids[a],ids[b]) for a,b in batch] for k,batch in offers.items()}
    active,pairs=journal.diversify(options)
    require(active=="exchange","No cross-partner gap")
    matched=[p for p in options["repeat"] if any(t in journal.single_partner() for t in p)]
    require(sorted(t for p in pairs for t in p)==sorted(t for p in matched for t in p),
            "Different exposure")
    voice.record(stage="request",seed=n,selected=active,gaps=journal.single_partner(),request=pairs,
                 matched=matched,parent=start,source=voice.fingerprint(data["W"]))
    support=[]
    for arm,chosen in ((active,pairs),("repeat",matched)):
        events=collect(core,data["cfg"],arm,folder,n,examples=study_pairs(arm,chosen,ids))
        require(all(all(e["observed"]) for e in events),"Incomplete lesson")
        result,before,after=learn(data,events)
        save(folder,arm,n,result,before,after)
        support.append(result["statistics"]["counts"].tolist())
        remaining=ActiveExperience.from_state(result["experience"]).single_partner()
        voice.record(stage="recheck",arm=arm,gaps=remaining)
        require(marker(core)==start and torch.equal(core.spiking_language_loop.w_projector,data["W"])
                and voice.frozen(core)==data["frozen"] and all(
                    torch.equal(getattr(core.dendritic_plateau_readout,k),data["memory"][k])
                    for k in voice.BANK),"Unrecovered state")
    require(support[0]==support[1],"Mismatched support")
    voice.record(stage="checked",seed=n,selected=active)


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]))
