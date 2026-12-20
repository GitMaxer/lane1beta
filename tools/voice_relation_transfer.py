"""Evaluate four entire frozen histories. No test-conditioned routing or online learning."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_interleaved import capture
from rescore_population_credit import load,require,select
from probe_voice_role_fork import marker

ARMS=("separate","ac_only","bd_only","ac_bd")


def schedule():
    # Order fixed in advance. Every scene gets the two complementary questions.
    scenes=[
        ("Bob","David","cup",False,"bd"),
        ("Alice","Bob","coin",True,"old"),
        ("Carol","Alice","cup",True,"ac"),
        ("Carol","David","coin",False,"old"),
        ("Alice","Carol","coin",False,"ac"),
        ("Bob","Carol","cup",True,"old"),
        ("David","Bob","coin",True,"bd"),
        ("David","Alice","cup",False,"old")]
    items=[]
    for half in range(2):
        for j in range(len(scenes)):
            i=(j+3*half)%len(scenes)
            a,b,noun,inverse,group=scenes[i]
            when="Today" if i in (0,2,3,5) else "Yesterday"
            event=(f"{when} {b} received a {noun} from {a}." if inverse
                   else f"{when} {a} gave {b} a {noun}.")
            variant=(i%2)^(i//4)^half
            recipient=(i//2%2)^half
            verb=(("gave","received"),("handed over","got"))[variant][recipient]
            items.append(dict(group=group,scene=i,event=event,giver=a,receiver=b,
                              variant=bool(variant),recipient=bool(recipient),
                              prompt=f"{event} Who {verb} the {noun}?",expected=(b if recipient else a)+"."))
    return items


def main(folder,n):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    from ziwago.cognition.language.local_projector import LocalProjector
    from types import SimpleNamespace
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    np.random.seed(n)
    def profile(k):
        return torch.load(folder/f"{k}{n}.pt",map_location="cpu",weights_only=True)
    records=load(folder,f"relations{n}")
    base=profile("joint")
    data=profile("separate")
    cfg=data["cfg"]
    require(n==cfg["seed"] and torch.equal(base["W"],data["W"]),"Invalid profiles")
    lessons=select(records,"lesson",arm="ac_bd")
    models={"separate":data["W"], "ac_bd":profile("ac_bd")["W"]}
    for arm,subset in (("ac_only",lessons[:4]),("bd_only",lessons[4:])):
        shadow=SimpleNamespace(w_projector=base["W"].clone(),d_features=base["W"].shape[0],
                               token_ids=base["ids"],last_spike_nonzero=True)
        local=LocalProjector.resume(shadow,base["statistics"])
        for lesson in subset:
            shadow.last_features=torch.tensor(lesson["x"],dtype=base["W"].dtype)
            require(local.observe(shadow,lesson["target"]),"Missing teaching observation")
        local.commit(shadow)
        models[arm]=shadow.w_projector
    core=voice.build(cfg)
    voice.restore(core,data,"native")
    start=marker(core)
    voice.record(stage="spec",seed=n,config=cfg,parent=start,ids=data["ids"],max_tokens=8,
                 beam=1,branch=1,correction=voice.fingerprint(data["event_correction"]))
    for arm in ARMS:
        w=models[arm]
        if arm!="separate":
            ref,=select(records,"fitted",arm=arm)
            require(ref["projector"]==voice.fingerprint(w),"Unverified weights")
        # Only the disposable lab projector changes between whole histories.
        core.spiking_language_loop.w_projector.copy_(w)
        voice.record(stage="branch",arm=arm,projector=voice.fingerprint(w))
        with core.evaluation_context():
            require(marker(core)==start,"Initial state changed")
            for j,item in enumerate(schedule()):
                out=capture(core,cfg,item["prompt"],None)
                expected=core.encode_text(item["expected"])+[core.eos_token_id]
                require(len(expected)==3 and set(expected)<=set(data["ids"]),"Target issue")
                voice.record(stage="free",arm=arm,index=j,expected=item["expected"],target=expected[0],
                             exact=out["ids"]==expected,**out)
        require(marker(core)==start and voice.frozen(core)==data["frozen"] and
                torch.equal(core.spiking_language_loop.w_projector,w) and
                all(torch.equal(getattr(core.dendritic_plateau_readout,k),data["memory"][k])
                    for k in voice.BANK),"Unrecovered state or weight update")
    voice.record(stage="checked",seed=n,parent=start)


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]))
