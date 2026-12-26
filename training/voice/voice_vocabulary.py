"""A matched test of vocabulary extension with retention of the old covariance.

Start from the error-led profile in each seed. The two sources expose every
participant once in each direction. No inference path imports the curriculum.
"""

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
from voice_curriculum import PEOPLE,views
from rescore_population_credit import load,require,select
from probe_voice_role_fork import marker

PEOPLE8=PEOPLE+("Tom","Lisa")
SOURCES={
    "island":((0,1),(2,3),(4,5),(6,7)),
    "links":((0,6),(2,3),(4,5),(1,7)),
}


def lessons(key):
    for reverse in (False,True):
        for j,(a,b) in enumerate(SOURCES[key]):
            if reverse:
                a,b=b,a
            pair=views(a,b,"bag",when="Today",inverse=reverse,people=PEOPLE8)
            yield f"{key}_{j}_{int(reverse)}",(PEOPLE8[a],PEOPLE8[b]),pair


def test_new():
    # Keep the new participants out of their training pairs in both arms.
    for reverse in (False,True):
        group=[]
        for i,(a,b) in enumerate(((6,2),(7,3),(6,4),(7,5))):
            if reverse:
                a,b=b,a
            pairs=views(a,b,("hat","bike","toy","coat")[i],inverse=(i%2==1)^reverse,
                        when="Yesterday",people=PEOPLE8)
            group.extend(pairs[::-1] if (i%2==0)^reverse else pairs)
        yield "new_"+str(int(reverse)),group


def main(folder,n):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    from ziwago.cognition.language.experience import ActiveExperience
    from ziwago.cognition.language.local_projector import LocalProjector
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    np.random.seed(n)
    data=torch.load(folder/f"repair{n}.pt",map_location="cpu",weights_only=True)
    spec,=select(load(folder,f"explore{n}"),"commit",arm="repair")
    cfg=data["cfg"]
    require(n==cfg["seed"] and voice.fingerprint(data["W"])==spec["projector"],"Incorrect base")
    core=voice.build(cfg)
    voice.restore(core,data,"native")
    loop=core.spiking_language_loop
    old=ActiveExperience.from_state(data["experience"])
    ids=[]
    for person in PEOPLE8:
        t,=core.encode_text(person)
        ids.append(t)
    journal=old.extended(ids)
    options={k:[(ids[a],ids[b]) for a,b in batch] for k,batch in SOURCES.items()}
    active=journal.propose(options)
    require(active is not None,"No new experiences")
    loop.ensure_tokens(ids)
    require(list(loop.token_ids)==data["ids"]+ids[-2:] and
            torch.equal(loop.w_projector[:,:-2],data["W"]),"Destructive vocabulary growth")
    learner=LocalProjector.resume(loop,data["statistics"])
    require(torch.equal(learner.gram,data["statistics"]["gram"]) and
            torch.equal(learner.cross[:,:-2],data["statistics"]["cross"]) and
            not learner.cross[:,-2:].count_nonzero(),"Lost sufficient statistics")
    start=marker(core)
    voice.record(stage="extend",seed=n,source=spec["projector"],ids=loop.token_ids,people=ids,
                 before=old.stats(),after=journal.stats(),gains=journal.gains(options),
                 selected=active,parent=start,shape=list(loop.w_projector.shape),
                 ridge=learner.ridge,old_support=spec["support"])
    # The two new columns have zero support until a full lesson is verified.
    # No prediction from their initialization is used to source an answer.
    base=dict(data,ids=list(loop.token_ids),W=loop.w_projector.clone(),experience=journal.state_dict())
    supports=[]
    for key in [active,*[k for k in options if k!=active]]:
        events=collect(core,cfg,key,folder,n,examples=lessons(key))
        require(all(all(e["observed"]) for e in events),"Incomplete vocabulary lesson")
        result,before,after=learn(base,events)
        save(folder,key,n,result,before,after)
        supports.append(result["statistics"]["counts"].tolist())
        require(marker(core)==start and torch.equal(loop.w_projector,base["W"]) and
                voice.frozen(core)==data["frozen"] and all(
                    torch.equal(getattr(core.dendritic_plateau_readout,k),data["memory"][k])
                    for k in voice.BANK),"Unrecovered state")
    require(supports[0]==supports[1],"Different lexical support")
    voice.record(stage="checked",seed=n,selected=active)


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]))
