"""Train only the retrieval scalar and the single SLL projector on prior verified events."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
from types import SimpleNamespace
from pathlib import Path
import sys
sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from voice_selective_fit import read
from voice_relation_axis import active_bank
from voice_phase_refresh import recode
from rescore_population_credit import load,require,select


def bank_for(src,n,profile):
    original={ep["uid"]:ep for ep in active_bank(src,n)}
    job=load(src,f"refresh{n}")
    result,=select(job,"commit")
    require(result["projector"]==voice.fingerprint(profile["W"]),"Source W mismatch")
    new={ep["uid"]:ep for ep in read(src,"events_refresh",n)}
    for uid in result["replaced"]:
        require(new[uid]["targets"]==original[uid]["targets"],"Substituted instruction")
        original[uid]=new[uid]
    require(len(original)==len(profile["experience"]["receipts"]),"Incomplete training set")
    for ep in original.values():
        x=recode(ep,profile["role_basis"])
        for j,labels in enumerate(ep["targets"]):
            require(ep["pair"][j]==labels[0] and labels.count(ep["pair"][1-j])==1,
                    "Require unambiguous counterpart supervision")
            yield x[j*7:(j+1)*7],labels,ep["pair"][1-j],tuple(sorted(ep["pair"]))


def expanded_bank(d,n):
    """Verified pre-read vectors for all acquired relations at the new length."""
    src=d.parent/"voice_selective_memory"
    yield from bank_for(src,n,read(src,"refresh",n))
    for stem,tape in (("grow","events_native"),("teach","events_native_send")):
        log=load(d,f"{stem}{n}")
        keep=select(log,"support")[0]["matched"]
        rows=read(d,tape,n)
        for i in keep:
            ep=rows[i]
            require(ep["hash"]==voice.fingerprint(ep["x"]) and all(ep["flags"]),"Invalid event tape")
            start=0
            for j,row in enumerate(ep["targets"]):
                other=ep["pair"][1-j]
                require(row[0]==ep["pair"][j] and row.count(other)==1,"Ambiguous supervision")
                yield ep["x"][start:start+len(row)],row,other,tuple(sorted(ep["pair"]))
                start+=len(row)
            require(start==len(ep["x"]),"Extra observations")


def fit(d,n,extended=False):
    import torch
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop as SLL
    from ziwago.cognition.language.partner_trace import fit_gate,activation,read_population,counterpart
    from ziwago.cognition.language.local_projector import LocalProjector
    src=d.parent/"voice_selective_memory"
    profile=read(d,"sendbase",n) if extended else read(src,"refresh",n)
    arm="retimed" if extended else "trace"
    stats=profile["statistics"]
    ids=profile["ids"]
    require(profile["architecture_id"]==SLL.ALIGNED_PRODUCT and profile["cfg"]["seed"]==n and
            "retention" not in stats,"Incompatible prior")
    bank=list(expanded_bank(d,n) if extended else bank_for(src,n,profile))
    x=torch.cat([event for event,_,_,_ in bank])
    labels=[t for _,row,_,_ in bank for t in row]
    classes=torch.tensor([ids.index(t) for t in labels])
    y=torch.nn.functional.one_hot(classes,len(ids)).double()
    torch.testing.assert_close(x.double().T@x.double(),stats["gram"],atol=1e-10,rtol=1e-10)
    torch.testing.assert_close(x.double().T@y,stats["cross"],atol=1e-10,rtol=1e-10)
    # No position-specific coefficient. Both the positive and the negative
    # continuation events are taken from the same complete teaching frames.
    inputs=torch.cat([event[1:] for event,_,_,_ in bank])
    target=torch.tensor([t==other for _,row,other,_ in bank for t in row[1:]])
    edges=[edge for _,row,_,edge in bank for t in row[1:]]
    cv=torch.zeros(len(inputs),dtype=torch.float64)
    for edge in sorted(set(edges)):
        mask=torch.tensor([e==edge for e in edges])
        cv[mask]=activation(inputs[mask],fit_gate(inputs[~mask],target[~mask],stats["ridge"]))
    gate=fit_gate(inputs,target,stats["ridge"])
    if extended:
        prior=read(d,"sendtrace",n)
        require(profile["experience"]==prior["experience"] and profile["ids"]==prior["ids"]
                and torch.equal(prior["statistics"]["counts"],stats["counts"]),"Wrong prior")
        # A diagnostic label for measuring generalization only, never used to fit or read.
        long_positive=torch.tensor([len(row)>7 and t==other
                                    for _,row,other,_ in bank for t in row[1:]])
        previous=torch.tensor([len(row)>7 and row[i+1:i+2]==[other]
                               for _,row,other,_ in bank for i in range(1,len(row))])
        for label,g in (("frozen",activation(inputs,prior["partner_gate"])),("held_edge",cv)):
            voice.record(stage="timing",seed=n,arm=label,n=int(long_positive.sum()),
                         on=float(g[long_positive].mean()),early=float(g[previous].mean()))
    voice.record(stage="calibration",seed=n,edges=len(set(edges)),examples=len(inputs),yes=int(target.sum()),
                 held_positive=float(cv[target].mean()),held_negative=float(cv[~target].mean()),
                 squared_error=float((target.double()-cv).square().mean()),
                 mean_only=float(target.double().var(unbiased=False)),gate=voice.fingerprint(gate))
    modified=[]
    for event,row,other,edge in bank:
        trace=counterpart(event[0,384:512])
        z=event.clone()
        for i in range(1,len(event)):
            z[i,384:512]=read_population(event[i],trace,gate)
        modified.append(z)
    changed=torch.cat(modified)
    require(torch.equal(x[:,:384],changed[:,:384]) and torch.equal(x[:,512:],changed[:,512:])
            and all(torch.equal(a[0],b[0]) for a,(b,*_) in zip(modified,bank,strict=True)),
            "Interference outside retrieval")
    loop=SimpleNamespace(w_projector=profile["W"].clone(),d_features=len(profile["W"]),
                         token_ids=ids,last_spike_nonzero=True)
    fit=LocalProjector.resume(loop,stats)
    fit.retract(x,labels)
    for v,t in zip(changed,labels,strict=True):
        loop.last_features=v
        require(fit.observe(loop,t),"Missing teacher support")
    fit.commit(loop)
    require(torch.equal(fit.counts,stats["counts"]),"Counts drift")
    torch.testing.assert_close(changed.double().T@changed.double(),fit.gram,rtol=1e-10,atol=1e-10)
    torch.testing.assert_close(changed.double().T@y,fit.cross,rtol=1e-10,atol=1e-10)
    result=dict(profile,W=loop.w_projector,statistics=fit.state_dict(),architecture_id=SLL.PARTNER_TRACE,
                cfg=dict(profile["cfg"],onset_code="partner-trace"),partner_gate=gate)
    dest=d/f"{arm}{n}.pt"
    with dest.open("xb") as f:
        torch.save(result,f)
    loaded=read(d,arm,n)
    require(torch.equal(loaded["W"],result["W"]) and torch.equal(loaded["partner_gate"],gate)
            and profile["experience"]==loaded["experience"],"Save drift")
    voice.record(stage="commit",seed=n,arm=arm,support=fit.counts.tolist(),ids=ids,
                 source=voice.fingerprint(profile["W"]),projector=voice.fingerprint(result["W"]),
                 train_errors=int(((changed@result["W"]).argmax(1)!=classes).sum()),
                 total=len(x),modified=int((changed!=x).any(1).sum()))


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    require(sys.argv[2:] in ([],["--extended"]),"Unknown study")
    for n in (42,43):
        fit(Path(sys.argv[1]),n,bool(sys.argv[2:]))
    voice.record(stage="checked",seeds=[42,43])
