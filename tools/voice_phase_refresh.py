"""Re-observe verified vocabulary lessons after sensory alignment. Replace, never double-count."""
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_active import collect
from voice_selective_fit import read
from voice_selective_data import lexical_lessons
from voice_relation_axis import active_bank
from rescore_population_credit import load,require,select
from probe_voice_role_fork import marker


def recode(event,basis):
    from ziwago.cognition.language.role_product import role_product
    x=event["x"].clone()
    require(voice.fingerprint(x)==event["hash"] and all(event["flags"]) and
            len(x)==14 and list(map(len,event["targets"]))==[7,7],"Incomplete teaching tape")
    for pos in (0,7):
        x[pos,384:512]=role_product(x[pos,:64],basis)
    return x


def main(d,n):
    import torch
    import numpy as np
    from ziwago.cognition.language.local_projector import LocalProjector
    np.random.seed(n)
    # The same teacher, memory, growing vocabulary and initial W as grow{n}.
    old=read(d,"selective",n)
    data=read(d,"width",n)
    cfg=old["cfg"]
    grow=load(d,f"grow{n}")
    spec,=select(grow,"spec")
    require(spec["source"]==voice.fingerprint(old["W"]) and cfg["seed"]==n
            and spec["ids"]==data["ids"] and cfg==data["cfg"],"Inconsistent start")
    core=voice.build(cfg)
    voice.restore(core,dict(old,phase_map=data["phase_map"]),"native")
    loop=core.spiking_language_loop
    examples=list(lexical_lessons())
    loop.ensure_tokens([t for _,_,batch in examples for _,a in batch for t in core.encode_text(a)])
    start=marker(core)
    require(loop.token_ids==spec["ids"] and start==spec["parent"] and
            torch.equal(loop.w_projector[:,:len(old["ids"])],old["W"]),"Wrong vocabulary or state")
    voice.record(stage="spec",seed=n,parent=start,teacher=spec["source"],source=voice.fingerprint(data["W"]))
    new=collect(core,cfg,"refresh",d,n,examples=examples)
    require(start==marker(core) and voice.frozen(core)==old["frozen"] and all(
            torch.equal(getattr(core.dendritic_plateau_readout,k),old["memory"][k])
            for k in voice.BANK),"Teacher drift")
    bank={ep["uid"]:ep for ep in active_bank(d,n)}
    original={key:recode(ep,data["role_basis"]) for key,ep in bank.items()}
    active=dict(original)
    replaced=[]
    kept=[]
    for i in range(0,len(new),2):
        chunk=new[i:i+2]
        if not all(e["uid"] in bank and all(e["flags"]) for e in chunk):
            kept.extend(e["uid"] for e in chunk)
            continue
        for e in chunk:
            uid=e["uid"]
            require(e["targets"]==bank[uid]["targets"] and e["views"]==bank[uid]["views"],
                    "Changed supervision")
            active[uid]=recode(e,data["role_basis"])
            replaced.append(uid)
    require(replaced,"No paired refresh")
    ids=data["ids"]
    shadow=SimpleNamespace(w_projector=data["W"].clone(),d_features=len(data["W"]),
                           token_ids=ids,last_spike_nonzero=True)
    local=LocalProjector.resume(shadow,data["statistics"])
    targets=[sum(e["targets"],[]) for e in bank.values()]
    cols=torch.tensor([ids.index(t) for batch in targets for t in batch])
    labels=torch.nn.functional.one_hot(cols,len(ids)).double()

    def verify(tapes):
        x=torch.cat(list(tapes.values())).double()
        torch.testing.assert_close(x.T@x,local.gram,rtol=1e-10,atol=1e-10)
        torch.testing.assert_close(x.T@labels,local.cross,rtol=1e-10,atol=1e-10)
        require(torch.equal(local.counts,labels.sum(0).long()),"Changed counts")
    verify(original)
    for uid in replaced:
        target=sum(bank[uid]["targets"],[])
        local.retract(original[uid],target)
        for x,t in zip(active[uid],target,strict=True):
            shadow.last_features=x
            require(local.observe(shadow,t),"Lost teaching support")
    verify(active)
    local.commit(shadow)
    result=dict(data,W=shadow.w_projector,statistics=local.state_dict())
    with (d/f"refresh{n}.pt").open("xb") as file:
        torch.save(result,file)
    disk=read(d,"refresh",n)
    require(torch.equal(disk["W"],result["W"]) and disk["experience"]==data["experience"],
            "Bad local update")
    voice.record(stage="commit",seed=n,arm="refresh",projector=voice.fingerprint(result["W"]),
                 replaced=replaced,skipped=kept,counts=local.counts.tolist(),
                 delta=float((result["W"]-data["W"]).norm()))
    voice.record(stage="checked",seed=n,parent=start)


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    main(Path(sys.argv[1]),int(sys.argv[2]))
