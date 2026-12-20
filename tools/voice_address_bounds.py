"""Audit one frozen SLL decision, without adding logits to the decoder."""
from __future__ import annotations


def minimum_gap(mass, kernel, fixed, winner):
    """Minimum winner-vs-rival gap over every common address permutation.

    Rearrangement inequality: match the largest mass with the most negative
    column difference. Return a witness, including ties. Float64 arithmetic.
    """
    import torch
    if (mass.ndim!=1 or fixed.ndim!=1 or kernel.shape!=(mass.numel(),fixed.numel())
            or not mass.numel() or fixed.numel()<2 or type(winner) is not int
            or not 0<=winner<len(fixed) or (mass<0).any()
            or any(not v.isfinite().all() for v in (mass,kernel,fixed))):
        raise ValueError("Invalid address map or vocabulary")
    m,k,b=(v.double() for v in (mass,kernel,fixed))
    by_mass=m.argsort(descending=True)
    rivals=[]
    for j in range(len(b)):
        if j==winner:
            continue
        diff=k[:,winner]-k[:,j]
        perm=torch.empty_like(by_mass)
        perm[diff.argsort()]=by_mass
        rivals.append((float(b[winner]-b[j]+m[perm]@diff),j,perm))
    return min(rivals,key=lambda x:x[0])


def audit(x,w,mass,e,t,ids):
    """Exact algebra of native coincidence features. No change to sensory input."""
    import torch
    if x.shape!=(516,) or w.shape!=(516,len(ids)):
        raise ValueError("Expected the compact single-projector profile")
    z=x@w
    top=int(z.argmax())
    second=int(z.topk(2).indices[1])
    blocks={}
    for name,i,j in (("current",0,64),("history",64,128),("transition",128,384),
                     ("population",384,512),("rate",512,516)):
        y=x[i:j].double()@w[i:j].double()
        blocks[name]=dict(norm=float(x[i:j].norm()),weight=float(w[i:j].norm()),
                          logits=y.tolist(),gap=float(y[top]-y[second]),
                          span=float(y.max()-y.min()))
    fixed=x.double().clone()
    fixed[384:512]=0
    fixed=fixed@w.double()
    kernel=e.double()@t.double()@w[384:512].double()
    raw=mass.double()@kernel
    torch.testing.assert_close(fixed+raw,z.double(),atol=2e-6,rtol=1e-5)
    gap,j,perm=minimum_gap(mass,kernel,fixed,top)
    witness=fixed+mass[perm].double()@kernel
    torch.testing.assert_close(witness[top]-witness[j],witness.new_tensor(gap))
    # Verify a concrete counterfactual with the real storage precision of W.
    altered=x.clone()
    altered[384:512]=mass[perm]@e@t
    worst=altered@w
    torch.testing.assert_close(worst.double(),witness,atol=2e-6,rtol=1e-5)
    orbit=torch.stack([mass.roll(i) for i in range(len(mass))]).double()@kernel+fixed
    delta=orbit-orbit[0]
    return dict(ids=list(ids),scores=z.tolist(),winner=ids[top],second=ids[second],
        gap=float(z[top]-z[second]),blocks=blocks,mass_norm=float(mass.norm()),
        without_address=ids[int(fixed.argmax())],worst_gap=gap,rival=ids[j],
        worst_scores=worst.tolist(),worst_winner=ids[int(worst.argmax())],
        changed_rolls=int((orbit.argmax(1)!=top).sum()),shifts=len(mass)-1,
        max_roll_span=float((delta.max(1).values-delta.min(1).values).max()),
        address_only=ids[int(raw.argmax())],first_128_equal=bool(torch.equal(x[:64],x[64:128])))
