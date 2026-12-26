"""Adapt ONLY onset basis and refit the single W on recorded teaching events."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from voice_selective_fit import read
from rescore_population_credit import load,require,select


def active_bank(d,n):
    old=d.parent/"voice_active_experience"
    study,=select(load(old,f"explore{n}"),"applied",arm="repair")
    original=[]
    for group in ("seed","batch_c","next_batch_b",study["source"],"links"):
        original.extend(read(old,"events_"+group,n))
    accepted=set(select(load(d,f"grow{n}"),"support")[0]["accepted"])
    original.extend(e for e in read(d,"events_growth",n) if e["uid"] in accepted)
    require(len(original)==len({e["uid"] for e in original})==33+len(accepted),"Unexpected membership")
    return original


def fit_basis(x,ridge):
    """Least squares contrast. Paired order supplied by trusted teaching metadata.

    No feature of a prompt string or token identity is used. Pair participants
    reverse across lessons. The fitted scalar acts only inside role_product.
    """
    from ziwago.cognition.language.role_product import fit_ordered_basis
    return fit_ordered_basis(x,ridge)


def margin(x,basis):
    return (x.double()-basis["center"].double())@basis["axis"].double()/basis["scale"].double()


def main(d,n):
    import torch
    from ziwago.cognition.language.local_projector import LocalProjector
    from ziwago.cognition.language.role_product import role_product
    p=read(d,"plain",n)
    stats=p["statistics"]
    events=active_bank(d,n)
    require(len(events)==len(p["experience"]["receipts"]),"Unexpected receipt count")
    rows=[]
    for e in events:
        require(all(e["flags"]) and e["hash"]==voice.fingerprint(e["x"]) and
                e["pair"]==[t[0] for t in e["targets"]],"Bad physical evidence")
        rows.extend([e["x"][0],e["x"][len(e["targets"][0])]])
    onset=torch.stack(rows)
    x=onset[:,:64]
    y=[tid for e in events for tid in e["pair"]]
    require(len(x)==len(y) and len(x)%2==0,"Incomplete paired exposure")
    # The original signs may be flipped. Determine orientation on training
    # only. Assess generalization by leaving out both orders of each edge.
    expected=torch.tensor([1.,-1.]).repeat(len(events))
    current=margin(x,p["role_basis"])
    aligned=torch.zeros_like(current)
    edges=[tuple(sorted(e["pair"])) for e in events for _ in range(2)]
    held=torch.zeros_like(current)
    for edge in sorted(set(edges)):
        mask=torch.tensor([k==edge for k in edges])
        basis,orientation=fit_basis(x[~mask],stats["ridge"])
        held[mask]=orientation*margin(x[mask],basis)
        aligned[mask]=current[mask]*torch.sign((current[~mask]*expected[~mask]).sum())
    pairs=torch.tensor([" lent " in e["views"][0][1] for e in events for _ in range(2)])
    for name,mask in (("transfer",~pairs),("loan",pairs)):
        voice.record(stage="cv",seed=n,relation=name,n=int(mask.sum()),
                     prior=int((aligned[mask]*expected[mask]>0).sum()),
                     excluded_pair_correct=int((held[mask]*expected[mask]>0).sum()))
    learned,_=fit_basis(x,stats["ridge"])
    changed=onset.clone()
    for i,v in enumerate(x):
        torch.testing.assert_close(onset[i,384:512],role_product(v,p["role_basis"]))
        changed[i,384:512]=role_product(v,learned)
    loop=SimpleNamespace(w_projector=p["W"].clone(),d_features=len(p["W"]),token_ids=p["ids"],
                         last_spike_nonzero=True)
    local=LocalProjector.resume(loop,stats)
    local.retract(onset,y)
    for feature,target in zip(changed,y,strict=True):
        loop.last_features=feature
        require(local.observe(loop,target),"No active observation")
    local.commit(loop)
    require(torch.equal(local.counts,stats["counts"]),"Different teacher support")
    result=dict(p,W=loop.w_projector.clone(),statistics=local.state_dict(),role_basis=learned)
    target=d/f"axis{n}.pt"
    if target.exists():
        disk=read(d,"axis",n)
        require(torch.equal(disk["W"],result["W"]) and disk["ids"]==result["ids"]
                and disk["experience"]==result["experience"] and disk["cfg"]==result["cfg"]
                and all(torch.equal(disk["role_basis"][k],v) for k,v in learned.items())
                and all(torch.equal(disk["statistics"][k],result["statistics"][k])
                        for k in ("gram","counts","cross")), "Conflict with previous fit")
        voice.record(stage="verified_existing",seed=n)
    else:
        with target.open("xb") as file:
            torch.save(result,file)
    voice.record(stage="commit",seed=n,arm="axis",projector=voice.fingerprint(result["W"]),
                 original=voice.fingerprint(p["W"]),support=local.counts.tolist(),
                 role=voice.fingerprint(learned["axis"]),observations=len(x),groups=len(set(edges)))


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    for seed in (42,43):
        main(Path(sys.argv[1]),seed)
    voice.record(stage="checked",seeds=[42,43])
