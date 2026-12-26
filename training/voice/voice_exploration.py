"""Resume the active curriculum; acquire missing experiences before error-led review.

The only source of new target sequences is the paired teaching fixture.
The evaluator and its prompts are never imported by the learner.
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
from voice_active import collect,learn,save,opportunities,verify_lesson
from voice_curriculum import PEOPLE,OFFERS,material,views
from rescore_population_credit import load,require,select
from probe_voice_role_fork import marker


def study(style):
    """Known participant pairs. Surface changes never enter inference as features."""
    inverse,variant=divmod(style,2)
    for i,(a,b) in enumerate(OFFERS["batch_a"]):
        yield (f"study_{style}_{i}", (PEOPLE[a],PEOPLE[b]),
               views(a,b,"pen",when="Yesterday",inverse=bool(inverse),variant=bool(variant)))


def main(folder,n):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    from ziwago.cognition.language.experience import ActiveExperience
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    np.random.seed(n)
    initial=load(folder,f"teach{n}")
    choice,=select(initial,"decision")
    key=choice["selected"]
    p=torch.load(folder/f"{key}{n}.pt",map_location="cpu",weights_only=True)
    require(voice.fingerprint(p["W"])==select(initial,"commit",arm=key)[0]["projector"],
            "Mismatched learned projector")
    cfg=p["cfg"]
    require(n==cfg["seed"],"Wrong seed")
    core=voice.build(cfg)
    voice.restore(core,p,"native")
    start=marker(core)
    vocab=opportunities(core)
    journal=ActiveExperience.from_state(p["experience"])
    voice.record(stage="spec",seed=n,cfg=cfg,initial=key,parent=start,ids=p["ids"],
                 projector=voice.fingerprint(p["W"]))
    beginning=journal.stats()
    while (request:=journal.propose(vocab)) is not None:
        new=journal.unobserved(vocab[request])
        allowed={frozenset(pair) for pair in new}
        chosen=[ex for ex in material(request)
                if frozenset(core.encode_text(x)[0] for x in ex[1]) in allowed]
        require(len(chosen)==2*len(new),"Source coverage mismatch")
        voice.record(stage="request",source=request,gains=journal.gains(vocab),
                     unseen=new,lessons=[e[0] for e in chosen])
        events=collect(core,cfg,"next_"+request,folder,n,examples=chosen)
        p,before,after=learn(p,events)
        require(after["unseen_edges"]<before["unseen_edges"],"No new complete relations")
        journal=ActiveExperience.from_state(p["experience"])
        voice.restore(core,p,"native")
    save(folder,"expanded",n,p,beginning,journal.stats())
    voice.record(stage="pool_exhausted",options=journal.gains(vocab),stats=journal.stats())
    trials={}
    for i in range(4):
        name=f"study_{i}"
        lessons=list(study(i))
        events=collect(core,cfg,name,folder,n,examples=lessons)
        # Revalidate the lesson/response association against the independent
        # teaching source. Never accept generated token IDs as supervision.
        for event,lesson in zip(events,lessons,strict=True):
            verify_lesson(core,event,lesson)
            event["verified"]=True
        trials[name]=events
    policy=journal.repair(trials)
    voice.record(stage="review",**policy)
    if policy["selected"] is not None:
        chosen=policy["selected"]
        for label,source in (("repair",chosen),("easy",min(policy["errors"],key=lambda k:(policy["errors"][k],k)))):
            if label=="easy" and source==chosen:
                continue
            result,before,after=learn(p,trials[source])
            save(folder,label,n,result,before,after)
            voice.record(stage="applied",arm=label,source=source,
                         delta=float((result["W"]-p["W"]).norm()))
    require(marker(core)==start and torch.equal(core.spiking_language_loop.w_projector,p["W"])
            and voice.frozen(core)==p["frozen"] and all(
            torch.equal(getattr(core.dendritic_plateau_readout,k),p["memory"][k]) for k in voice.BANK),
            "Unexpected state change")
    voice.record(stage="checked",seed=n,parent=start,review=policy["selected"])


if __name__=="__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
