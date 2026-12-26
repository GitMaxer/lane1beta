"""Run one active teaching request against a trusted, paired JSON source.

No built-in corpus, correct-answer generator or evaluation inputs. Supply
only reviewed lessons. The teacher is responsible for semantic correctness.
"""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from voice_active import collect,learn,save
from rescore_population_credit import require
from probe_voice_role_fork import marker


def choose(journal,options):
    """Select on metadata only. Rank first, then partner diversity, then novelty."""
    gains=journal.gains(options)
    source=journal.propose(options)
    if source is None:
        return None
    if gains[source][0]:
        return source,"rank",options[source]
    focus=journal.diversify(options)
    if focus:
        return focus[0],"partner",focus[1]
    return source,"novelty",journal.unobserved(options[source])


def fetch(source,selected,requested,encode,journal):
    pairs={frozenset(pair) for pair in requested}
    missing={tuple(x) for a,b in requested for x in ((a,b),(b,a))}
    seen=set()
    lessons=[]
    for row in source["offers"][selected]:
        people=row["pair"]
        expected=tuple(encode(name) for name in people)
        if frozenset(expected) not in pairs:
            continue
        for lesson in row["lessons"]:
            uid=lesson["uid"]
            require(isinstance(uid,str) and uid.strip() and uid not in seen and not journal.contains(uid),
                    "Lesson ID is empty, reused or already committed")
            order=lesson["people"]
            edge=tuple(encode(name) for name in order)
            require(edge in missing and frozenset(edge)==frozenset(expected),"Wrong teaching direction")
            views=lesson["views"]
            require(len(views)==2 and all(type(pair) is list and len(pair)==2 and
                    all(isinstance(s,str) and s.strip() for s in pair) for pair in views)
                    and views[0][0]!=views[1][0],"Expected two separate questions")
            missing.remove(edge)
            seen.add(uid)
            lessons.append((uid,order,views))
    require(not missing,"A requested direction is missing")
    # Present the first orientation of each pair before presenting its
    # reverse. This keeps the two views together and matches the live lab.
    return lessons[::2]+lessons[1::2]


def run(profile,teacher,destination):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    from ziwago.cognition.language.experience import ActiveExperience
    from ziwago.cognition.language.local_projector import LocalProjector
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    require(not destination.exists(),"Choose a new directory")
    base=torch.load(profile,map_location="cpu",weights_only=True)
    source=voice.read(teacher)
    cfg=base["cfg"]
    n=cfg["seed"]
    np.random.seed(n)
    core=voice.build(cfg)
    voice.restore(core,base,"native")
    loop=core.spiking_language_loop
    LocalProjector.resume(loop,base["statistics"]).commit(loop)
    require(torch.equal(loop.w_projector,base["W"]),"Inconsistent profile statistics")
    def encode(name):
        require(isinstance(name,str) and name.strip(),"Missing participant name")
        token,=core.encode_text(name)
        return token
    journal=ActiveExperience.from_state(base["experience"]).extended([encode(k) for k in source["identities"]])
    options={k:[tuple(encode(v) for v in row["pair"]) for row in rows] for k,rows in source["offers"].items()}
    selection=choose(journal,options)
    if selection is None:
        voice.record(stage="checked",reason="no_new_relation",coverage=journal.stats())
        return
    selected,reason,requested=selection
    voice.record(stage="request",source=selected,reason=reason,requested=requested,
                 gains=journal.gains(options),parent_W=voice.fingerprint(base["W"]))
    lessons=fetch(source,selected,requested,encode,journal)
    loop.ensure_tokens([t for _,_,pairs in lessons for _,label in pairs for t in core.encode_text(label)])
    require(set(journal.vocabulary)<=set(loop.token_ids) and
            torch.equal(loop.w_projector[:,:len(base["ids"])],base["W"]),"Uncovered identities or old W changed")
    fork=dict(base,experience=journal.state_dict(),ids=list(loop.token_ids),W=loop.w_projector.clone())
    destination.mkdir(parents=True,exist_ok=False)
    initial=marker(core)
    events=collect(core,cfg,"request",destination,n,examples=lessons)
    require(all(all(e["observed"]) for e in events),"Unfinished lesson, no publication")
    result,before,after=learn(fork,events)
    require(marker(core)==initial and torch.equal(fork["W"],loop.w_projector)
            and voice.frozen(core)==base["frozen"] and all(
                torch.equal(getattr(core.dendritic_plateau_readout,k),base["memory"][k]) for k in voice.BANK),
            "Parent changed")
    save(destination,"learned",n,result,before,after)
    voice.record(stage="checked",seed=n,selected=selected,reason=reason)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("profile","teacher","destination"):
        parser.add_argument(key,type=Path)
    run(**vars(parser.parse_args()))
