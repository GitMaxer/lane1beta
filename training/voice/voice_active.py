"""An autonomous request for verified teaching pairs, then isolated counterfactuals.

Run with tools/limited_run.py. One output matrix. The extension to multiword
answers collects new sufficient statistics because a one-word stop is no
longer the requested target. The original profiles remain untouched.
"""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from voice_curriculum import PEOPLE, OFFERS, material
from rescore_population_credit import require
from probe_voice_role_fork import marker


class EventTape:
    def __init__(self):
        self.features=[]
        self.flags=[]
        self.pending=None

    def begin(self,loop,target):
        # A silent step has a position but is never evidence, even if a
        # previous nonzero feature is still cached by the loop.
        self.features.append(loop.last_features.new_zeros(loop.last_features.shape))
        self.flags.append(False)
        self.pending=target

    def observe(self,loop,target):
        require(self.pending==target and target is not None,"Unmatched teaching position")
        self.pending=None
        x=loop.last_features.clone()
        ok=bool(loop.last_spike_nonzero and x.isfinite().all() and x.norm()>0)
        self.features[-1]=x
        self.flags[-1]=ok
        return ok


def collect(core,cfg,key,folder,n,*,examples=None,event_hook=None):
    import torch
    loop=core.spiking_language_loop
    examples=list(material(key) if examples is None else examples)
    episodes=[]
    for start in range(0,len(examples),3):
        before=marker(core)
        with core.evaluation_context():
            for lesson in examples[start:start+3]:
                uid,people,pairs=lesson
                require(len(pairs)==len(people)==2 and len(set(people))==2,"Expected a paired lesson")
                targets=[core.encode_text(answer)+[core.eos_token_id] for _,answer in pairs]
                require(all(set(row)<=set(loop.token_ids) for row in targets),"Need vocabulary extension")
                require([core.encode_text(v) for v in people]==[[row[0]] for row in targets],
                        "Participant and first token differ")
                tape=EventTape()
                seen=[]
                predictions=[]
                def snapshot(prompt,pos,q,out,ids,scores,target):
                    tape.begin(loop,target)
                    if event_hook is not None:
                        event_hook(loop, out)
                    seen.append((prompt,pos,target,tuple(loop.last_mesh_vector_tick_ids)))
                    predictions.append(ids[int(scores.argmax())] if ids and loop.last_spike_nonzero else None)
                voice.collect(core,cfg,pairs,targets,tape,True,observer=snapshot)
                require([(p,i,t) for p,i,t,_ in seen]==
                        [(p,i,t) for (p,_),row in zip(pairs,targets) for i,t in enumerate(row)],
                        "Unaligned teacher trace")
                require(len(tape.flags)==len(seen),"Lost a decision")
                split=len(targets[0])
                complete=[all(tape.flags[:split]),all(tape.flags[split:])]
                x=torch.stack(tape.features)
                item=dict(uid=uid,pair=[r[0] for r in targets],views=pairs,targets=targets,
                          observed=complete,flags=tape.flags,ticks=[r[3] for r in seen],hash=voice.fingerprint(x),
                          predictions=predictions)
                verify_lesson(core,item,lesson)
                voice.record(stage="observed",**item)
                episodes.append(dict(item,x=x))
        require(before==marker(core),"Teacher state drift")
    with (folder/f"events_{key}{n}.pt").open("xb") as f:
        torch.save(episodes,f)
    return episodes


def verify_lesson(core,event,source):
    uid,people,pairs=source
    ids=[core.encode_text(answer)+[core.eos_token_id] for _,answer in pairs]
    require(len(ids)==2 and event["uid"]==uid and event["targets"]==ids and
            [tuple(v) for v in event["views"]]==[tuple(v) for v in pairs] and
            [[i] for i in event["pair"]]==[core.encode_text(p) for p in people],
            "Unverified lesson")


def learn(base,episodes):
    import torch
    from ziwago.cognition.language.experience import ActiveExperience
    from ziwago.cognition.language.local_projector import LocalProjector
    ids=base["ids"]
    shadow=SimpleNamespace(w_projector=base["W"].clone(),d_features=base["W"].shape[0],
                           token_ids=ids,last_spike_nonzero=True)
    journal=ActiveExperience.from_state(base["experience"])
    require("statistics" in base or not journal.stats()["completed"],"Missing history for adaptation")
    local=(LocalProjector.resume(shadow,base["statistics"]) if "statistics" in base
           else LocalProjector(shadow.d_features,ids))
    before=journal.stats()
    for ep in episodes:
        key=ep["uid"]
        rows=ep["targets"]
        require(len(rows)==2 and all(rows),"Both perspectives are required")
        count=sum(map(len,rows))
        mask=ep["flags"]
        require(len(mask)==count and all(type(f) is bool for f in mask)
                and tuple(ep["x"].shape)==(count,shadow.d_features)
                and list(ep["observed"])==[all(mask[:len(rows[0])]),all(mask[len(rows[0]):])],
                "Unaligned event coverage")
        require(voice.fingerprint(ep["x"])==ep["hash"] and ep["pair"]==[t[0] for t in ep["targets"]],
                "Teaching receipt mismatch")
        if journal.contains(key):
            raise ValueError("Duplicate teaching event")
        flags=ep["observed"]
        if all(flags):
            require(all(ep["flags"]),"Partial supervision")
            for x,t in zip(ep["x"],sum(ep["targets"],[]),strict=True):
                shadow.last_features=x
                require(local.observe(shadow,t),"Silent credit")
        journal.observe(key,ep["pair"],observed=flags,committed=all(flags))
    local.commit(shadow)
    require(torch.isfinite(shadow.w_projector).all(),"Bad local commit")
    # Publish both changes together, never count a failed or partial fit.
    return dict(base,W=shadow.w_projector,statistics=local.state_dict(),
                experience=journal.state_dict()),before,journal.stats()


def save(folder,key,n,profile,before,after):
    import torch
    path=folder/f"{key}{n}.pt"
    with path.open("xb") as f:
        torch.save(profile,f)
    disk=torch.load(path,map_location="cpu",weights_only=True)
    require(torch.equal(disk["W"],profile["W"]) and disk["experience"]==profile["experience"]
            and all(disk[field]==profile[field] for field in ("ids","cfg","frozen"))
            and all(torch.equal(disk["statistics"][k],profile["statistics"][k])
                    for k in ("gram","cross","counts"))
            and all(torch.equal(disk["memory"][k],profile["memory"][k]) for k in voice.BANK),
            "Profile roundtrip failure")
    voice.record(stage="commit",arm=key,before=before,after=after,ids=disk["ids"],
                 projector=voice.fingerprint(disk["W"]),support=disk["statistics"]["counts"].tolist())


def opportunities(core):
    def participant(i):
        tok,=core.encode_text(PEOPLE[i])
        return tok
    return {key:[(participant(a),participant(b)) for a,b in batch] for key,batch in OFFERS.items()}


def main(folder,n,controls=False):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    from ziwago.cognition.language.experience import ActiveExperience
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    np.random.seed(n)
    path=folder/f"seed{n}.pt" if controls else folder.parent/"voice_integration_trace"/f"forms{n}.pt"
    base=torch.load(path,map_location="cpu",weights_only=True)
    cfg=base["cfg"]
    require(cfg["seed"]==n,"Seed mismatch")
    core=voice.build(cfg)
    voice.restore(core,base,"native")
    loop=core.spiking_language_loop
    if not controls:
        taught=[t for _,_,pairs in material("seed") for _,answer in pairs for t in core.encode_text(answer)]
        loop.ensure_tokens(taught)
        participants=[core.encode_text(p)[0] for p in PEOPLE]
        require(loop.token_ids[:len(base["ids"])]==base["ids"] and len(loop.token_ids)==13,
                "Unexpected BPE ids")
        voice.record(stage="vocabulary",seed=n,old=base["ids"],new=loop.token_ids,people=participants,
                     config=cfg,base=voice.fingerprint(base["W"]))
        base=dict(base,ids=list(loop.token_ids),W=torch.zeros_like(loop.w_projector),
                  experience=ActiveExperience(participants).state_dict())
        loop.w_projector.zero_()
        episodes=collect(core,cfg,"seed",folder,n)
        base,before,after=learn(base,episodes)
        save(folder,"seed",n,base,before,after)
        loop.w_projector.copy_(base["W"])
    pool=opportunities(core)
    diary=ActiveExperience.from_state(base["experience"])
    selected=diary.propose(pool)
    voice.record(stage="decision",options=pool,gains=diary.gains(pool),selected=selected,
                 controls=controls,source=voice.fingerprint(base["W"]))
    require(selected is not None,"No eligible next experience")
    arms=[k for k in pool if k!=selected] if controls else [selected]
    for key in arms:
        episodes=collect(core,cfg,key,folder,n)
        result,before,after=learn(base,episodes)
        save(folder,key,n,result,before,after)
        novel=ActiveExperience.from_state(result["experience"])
        voice.record(stage="feedback",arm=key,remaining=novel.gains(pool),request=novel.propose(pool))
    require(voice.frozen(core)==base["frozen"] and torch.equal(loop.w_projector,base["W"]) and
            all(torch.equal(getattr(core.dendritic_plateau_readout,k),base["memory"][k])
                for k in voice.BANK),"Unexpected weights changed")
    voice.record(stage="checked",seed=n,selected=selected,arms=arms)


if __name__=="__main__":
    if sys.argv[3:] not in ([],["--controls"]):
        raise SystemExit("Expected folder seed [--controls]")
    main(Path(sys.argv[1]),int(sys.argv[2]),bool(sys.argv[3:]))
