"""State- and role-controlled measurements in the compact frozen SLL."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_active_eval import rollout
from voice_selective_fit import read
from rescore_population_credit import load,require,select
from probe_voice_role_fork import marker
from voice_detail_cycle import state
from voice_detail_growth_data import queries


def scenarios():
    for key,a,b,inv in (("original","Rose","Jack",True),("active","Rose","Jack",False),
                        ("inverted","Jack","Rose",True),("person","Rose","Tom",True)):
        for i,(prompt,gold) in enumerate(queries(a,b,"card","Yesterday",inv)):
            yield key+str(i),prompt,gold


def probe(d,n,stem):
    import json
    import torch
    import numpy as np
    from ziwago.cortex.afferent_delivery import delivery_experiment
    np.random.seed(n)
    prev=d.parent/"voice_detail_memory"
    data=read(prev if stem=="grown" else d,stem,n)
    cfg=data["cfg"]
    core=voice.build(cfg)
    voice.restore(core,data,"native")
    start=marker(core)
    loop=core.spiking_language_loop
    rows=[json.loads(line) for line in (prev/"demo.log").read_text().splitlines() if line.startswith("{")]
    demo=select(rows,"free")
    require(demo[-1]["prompt"]==next(scenarios())[1],"Wrong diagnostic")
    tape=[]
    voice.record(stage="spec",seed=n,stem=stem,cfg=cfg,W=voice.fingerprint(data["W"]),ids=data["ids"])
    with core.evaluation_context():
        for k in range(3):
            if k:
                for q in (demo[:3] if k==1 else demo*3):
                    with delivery_experiment(core,"last-cohort"):
                        h,_=rollout(core,cfg,q["prompt"],10)
                    if n==43 and stem=="grown" and k==1:
                        require(h["ids"]==q["ids"] and h["ticks"]==q["ticks"],"Prefix drift")
            parent=marker(core)
            snapshot=state(core)
            for tag,prompt,answer in scenarios():
                with core.evaluation_context(),delivery_experiment(core,"last-cohort"):
                    require(marker(core)==parent,"Parent changed")
                    result,steps=rollout(core,cfg,prompt,10)
                    if n==43 and stem=="grown" and tag=="original0" and k==1:
                        require(result["ids"]==demo[-1]["ids"] and result["ticks"]==demo[-1]["ticks"],
                                "Jack failure not reproduced")
                    gold=core.encode_text(answer)+[core.eos_token_id]
                    x=torch.stack([s.pop("x") for s in steps])
                    trace=loop.partner_trace.clone()
                    for s in steps:
                        s.pop("unbound_population",None)
                    tape.append(dict(condition=k,tag=tag,x=x,trace=trace,gold=gold,ids=result["ids"]))
                    voice.record(stage="sample",condition=k,tag=tag,expected=answer,gold=gold,
                                 exact=gold==result["ids"],before=snapshot,parent=parent,
                                 trace=voice.fingerprint(trace),features=voice.fingerprint(x),
                                 gate=steps[5]["read_gate"] if len(steps)>5 else None,**result)
                require(marker(core)==parent and snapshot==state(core),"Branch drift")
    require(marker(core)==start and torch.equal(loop.w_projector,data["W"])
            and voice.frozen(core)==data["frozen"],"Runtime drift")
    with (d/f"tape_{stem}{n}.pt").open("xb") as file:
        torch.save(tape,file)
    for s in tape:
        if len(s["ids"])<=5:
            continue
        x=s["x"][5]
        ids=data["ids"]
        def winner(v):
            return core.decode_tokens([ids[int((v@data["W"]).argmax())]])
        swaps={}
        for donor in tape:
            if donor["tag"]!=s["tag"] and donor["condition"]!=s["condition"]:
                continue
            y=x.clone()
            y[384:512]=donor["trace"]
            swaps[donor["tag"]+str(donor["condition"])]=winner(y)
        y=x.clone()
        y[384:512]=0
        z=x.clone()
        z[:384]=0
        z[512:]=0
        ix=ids.index(s["gold"][5])
        pred=ids.index(s["ids"][5])
        margin=x*(data["W"][:,ix]-data["W"][:,pred])
        voice.record(stage="counter",condition=s["condition"],tag=s["tag"],
                     prefix=s["ids"][:5]==s["gold"][:5],natural=winner(x),no_trace=winner(y),
                     only_read=winner(z),full_read=swaps[s["tag"]+str(s["condition"])],
                     margin=[float(v.sum()) for v in margin.split((64,64,256,64,64,4,64,64,64))],
                     swaps=swaps)
    voice.record(stage="checked",seed=n)


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_grad_enabled(False)
    probe(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
