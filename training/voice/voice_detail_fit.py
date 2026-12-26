"""Historical unaligned control. Use voice_detail_train for aligned learning."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
from pathlib import Path
from types import SimpleNamespace
import sys
import json
sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from voice_detail_data import lessons
from voice_selective_fit import read
from rescore_population_credit import require,select


def prepare(d,n):
    import torch
    from ziwago.cognition.language.experience import ActiveExperience
    data = read(d,"study",n)
    base = read(d.parent/"voice_event_focus","consolidated",n)
    require(data["source"] == voice.fingerprint(base["W"]) and data["cfg"]["seed"]==n
            and data["ids"][:len(base["ids"])]==base["ids"],"Mismatched parent")
    records = [json.loads(line) for line in (d/f"capture{n}.log").read_text(encoding="utf-8").splitlines()
               if line.startswith("{")]
    require(records[-1]["stage"]=="teacher" and records[-1]["n"]==n
            and records[-1]["questions"]==len(data["episodes"]),"Incomplete capture")
    capture=select(records,"capture")
    memory=select(records,"memory")
    rows=data["episodes"]
    for row,pair,log,meta in zip(rows,lessons(),capture,memory,strict=True):
        require(row["pair"]==pair and pair[0]==log["prompt"]==meta["prompt"]
                and row["gold"]==meta["ids"]==[s["target"] for s in log["trace"]]
                and row["observed"]==meta["observed"]==[s["observed"] for s in log["trace"]]
                and voice.fingerprint(row["memory"])==meta["trace"]
                and row["x"].shape==(len(row["gold"]),708)
                and all(voice.fingerprint(row["x"][j])==s["vector"] for j,s in enumerate(log["trace"])
                        if s["observed"]),"Raw evidence mismatch")
    return paired(data,base,n)


def paired(data,base,n):
    from ziwago.cognition.language.experience import ActiveExperience
    ledger=ActiveExperience.from_state(base["experience"])
    rows=data["episodes"]
    accepted=[]
    for i,(l,r) in enumerate(zip(rows[::2],rows[1::2],strict=True)):
        ids=[l["gold"][0],r["gold"][0]]
        flags=[all(v["observed"]) and bool((v["memory"].norm(dim=1)>0).all()) for v in (l,r)]
        key=f"details_v1_{i}"
        require(not ledger.contains(key) and r["gold"][5]==ids[0] and l["gold"][5]==ids[1],
                "Duplicate or mismatched teaching pair")
        if ledger.observe(key,ids,observed=flags,committed=all(flags)):
            accepted.extend([l,r])
    voice.record(stage="coverage",seed=n,accepted=len(accepted),attempts=len(rows),
                 coverage=ledger.stats(),parent_count=int(base["statistics"]["counts"].sum()))
    return data,base,ledger,accepted


def timing(rows, ridge):
    import torch
    from ziwago.cognition.language.detail_trace import fit_timing
    # The verified teacher annotates carrier, object, time in each answer.
    # Only training knows the utterance layout. Fit on all continuation events.
    groups=[{r["gold"][j] for r in rows} for j in (2,3,6)]
    labels=torch.tensor([[t in group for group in groups] for row in rows for t in row["gold"][1:]])
    x=torch.cat([r["x"][1:] for r in rows])
    return fit_timing(x,labels,ridge)


def fit(d,n):
    import torch
    from ziwago.cognition.language.detail_trace import read as recall
    from ziwago.cognition.language.local_projector import LocalProjector
    from ziwago.cognition.language.partner_trace import activation
    data,base,ledger,rows=prepare(d,n)
    ids=data["ids"]
    old=base["statistics"]
    gate=timing(rows,old["ridge"])
    # Old receipts are for an unextended request. Their measured x is
    # unchanged. Appending zeros preserves every historical inner product.
    width=rows[0]["x"].shape[1]
    loop=SimpleNamespace(w_projector=torch.zeros(width,len(ids)),d_features=width,
                         last_spike_nonzero=True,token_ids=ids)
    local=LocalProjector.resume(loop,dict(old,gram=torch.nn.functional.pad(old["gram"],(0,192,0,192)),
                                          cross=torch.nn.functional.pad(old["cross"],(0,0,0,192))))
    samples=[]
    for row in rows:
        x=row["x"].clone()
        for i,tid in enumerate(row["gold"]):
            if i:
                x[i,516:]=recall(x[i],row["memory"],gate)
            loop.last_features=x[i]
            require(local.observe(loop,tid),"Silent credit")
        samples.append(x)
    local.commit(loop)
    out=dict(base,cfg=data["cfg"],architecture_id=data["architecture_id"],detail_basis=data["basis"],
             detail_gate=gate,W=loop.w_projector,statistics=local.state_dict(),ids=ids,experience=ledger.state_dict())
    with (d/f"detail{n}.pt").open("xb") as f:
        torch.save(out,f)
    saved=read(d,"detail",n)
    require(torch.equal(saved["W"],loop.w_projector) and out["experience"]==saved["experience"],"Save drift")
    x=torch.stack(samples)
    y=torch.tensor([[ids.index(t) for t in row["gold"]] for row in rows])
    projected=x@out["W"]
    voice.record(stage="commit",seed=n,projector=voice.fingerprint(out["W"]),support=local.counts.tolist(),
                 correct=((projected.argmax(-1)==y).sum(0)).tolist(),examples=len(x),
                 partner=activation(x,base["partner_gate"]).mean(0).tolist(),
                 detail=x[:,:,516:].reshape(len(x),9,3,64).norm(dim=-1).mean(0).tolist())


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    for n in (42,43):
        fit(Path(sys.argv[1]),n)
