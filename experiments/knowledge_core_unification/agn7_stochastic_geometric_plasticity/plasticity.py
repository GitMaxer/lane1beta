"""Causal reward from observed physical *role swaps*, never a target token.
Four endpoint observations: AB/c0, BA/c0, AB/c1, BA/c1. Independent
context contrasts are retained; all role-identity scores include zeros.
Learn seven local log-gains from matched plus/minus trials, then validate
the assembled update on an independently sourced native panel.
"""
from __future__ import annotations
import numpy as np
from geometry import project_gains, ROLE, CONTEXT

def contrast_scores(endpoints):
    x=np.asarray(endpoints,float)
    if x.ndim!=3 or x.shape[0]!=4 or x.shape[2]<2 or not np.isfinite(x).all() or np.any((x!=0)&(x!=1)):
        raise ValueError("four actual binary zone event arrays")
    a,b,c,d=x
    p=a-b;q=c-d
    pc=p-p.mean(-1,keepdims=True);qc=q-q.mean(-1,keepdims=True)
    # Agreement of neuron identities, not just increased firing count.
    align=np.mean(pc*qc,axis=-1)
    strength=.5*(np.mean(pc**2,axis=-1)+np.mean(qc**2,axis=-1))
    count_drift=.5*(np.abs(p.mean(-1))+np.abs(q.mean(-1)))
    score=align+.125*strength-.50*count_drift
    support=np.count_nonzero(p,axis=-1)+np.count_nonzero(q,axis=-1)
    return score,support

def context_retention(old,new):
    a,b,c,d=np.asarray(old,float)
    e,f,g,h=np.asarray(new,float)
    ref=np.stack([a-c,b-d]);want=np.stack([e-g,f-h])
    mask=ref!=0
    return int(np.count_nonzero(mask&(ref==want))),int(np.count_nonzero(mask))

def perturbation(zones,seed):
    r=np.random.default_rng(seed)
    x=project_gains(r.choice([-1.,1.],size=(zones,7)))
    # Unit maximum in each zone, preserve role/context zero-mean.
    scale=np.maximum(np.max(abs(x),axis=-1,keepdims=True),1e-30)
    return x/scale

def elect(base,step,observations):
    """Each observation has baseline, plus, minus scores/support and
    exposure chemistry. No post-selection held samples enter this update.
    At least two positive independent measured phase responses per zone.
    """
    base=np.asarray(base,float);step=np.asarray(step,float)
    if base.ndim!=2 or base.shape[1]!=7 or step.shape!=base.shape or not observations:
        raise ValueError("local election ABI")
    z=len(base);scores={m:[] for m in ("base","plus","minus")}
    evidence={m:[] for m in ("plus","minus")}
    chemistry=[]
    for row in observations:
        for m in scores:
            s=np.asarray(row[m][0],float);n=np.asarray(row[m][1],int)
            if s.shape!=(z,) or n.shape!=(z,) or not np.isfinite(s).all():raise ValueError("score ABI")
            scores[m].append(s)
            if m!="base":evidence[m].append((s>np.asarray(row["base"][0])+1e-12)&(n>0))
        c=np.asarray(row["chemistry"],float)
        if c.shape!=(z,) or not np.isfinite(c).all() or np.any((c<0)|(c>1)):raise ValueError("chemical receipt")
        chemistry.append(c)
    base_s=np.mean(scores["base"],axis=0);p=np.mean(scores["plus"],axis=0)-base_s;m=np.mean(scores["minus"],axis=0)-base_s
    pn=np.sum(evidence["plus"],axis=0);mn=np.sum(evidence["minus"],axis=0)
    chemistry=np.mean(chemistry,axis=0)
    sign=np.where((p>1e-12)&(pn>=2)&(p>=m),1.,
                  np.where((m>1e-12)&(mn>=2)&(m>p),-1.,0.))
    # Local metabolic/chemical gate; never amplify beyond the measured probe.
    delta=.20*chemistry[:,None]*sign[:,None]*step
    candidate=project_gains(base+delta)
    return candidate,dict(signs=sign.astype(int).tolist(),plus_gain=p.tolist(),minus_gain=m.tolist(),
        plus_evidence=pn.tolist(),minus_evidence=mn.tolist(),chemical_gate=chemistry.tolist(),
        proposed_norm=np.linalg.norm(candidate-base,axis=1).tolist())

def permute_delta(base,candidate):
    base=np.asarray(base,float);d=np.asarray(candidate,float)-base
    v=d.copy()
    for group in (ROLE,CONTEXT):v[:,list(group)]=np.roll(d[:,list(group)],1,axis=1)
    out=base+v
    if np.max(abs(out-base))>.21 or np.max(abs(out))>.6000000001:raise ValueError("matched permutation exceeds bound")
    return out


def gate(base_scores,candidate_scores,retained,total,old_exact=True):
    """Independent calibration: no context-sign drop; actual role reward
    improves over base, and old A physically unchanged if B acquisition.
    Report denominator even if context preservation gate is vacuous.
    """
    b=np.asarray(base_scores,float);c=np.asarray(candidate_scores,float)
    if b.shape!=c.shape or not b.size or not np.isfinite(b).all() or not np.isfinite(c).all():
        raise ValueError("calibration ABI")
    if not 0<=retained<=total:raise ValueError("context receipts")
    gain=float(c.mean()-b.mean())
    ok=bool(gain>1e-12 and retained==total and old_exact)
    return ok,dict(gain=gain,base_mean=float(b.mean()),candidate_mean=float(c.mean()),
                   context_retained=retained,context_available=total,
                   old_exact=bool(old_exact),accepted=ok)
