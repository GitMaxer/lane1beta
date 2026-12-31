"""Cross-context operator learned only from jointly observed FIT strata.
Predict deliberately unobserved local tuples, retain source support and
qualify on source-disjoint CAL co-observed keys. Strong typed controls share
the exact same FIT observations. No inferred observation is written to M.
"""
import argparse,itertools,json,math
from pathlib import Path
from collections import Counter
import numpy as np
from .fixture import source_fixture
from .wave22_uncertainty import partial
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave17_hypergraph.hypergraph import observations
from ..blue_wave17_hypergraph.benchmark import FACETS
from ..blue_wave17_junction.junction import structure
from ..blue_wave18_ca3_source_gate.gate import require
from hashlib import sha256
from ..hkb.bound_world import paired

KEYS=tuple(itertools.product(range(3),repeat=2))
MISS=frozenset((i,i)for i in range(3))
def project_simplex(x):
    u=np.sort(x)[::-1];c=np.cumsum(u);rho=np.flatnonzero(u-(c-1)/np.arange(1,len(x)+1)>0)[-1]
    return np.maximum(x-(c[rho]-1)/(rho+1),0.)

def learn_operator(A,B,weights):
    # Row-stochastic transition, 6 free parameters. Equal source data to typed
    # transition counts; projected least squares, no held labels.
    P=np.ones((3,3))/3;A=np.asarray(A);B=np.asarray(B);w=np.asarray(weights);w=w/w.sum()
    L=max(1e-8,2*np.linalg.norm(A.T@(w[:,None]*A),2))
    for _ in range(300):
        grad=2*A.T@(w[:,None]*(A@P-B));new=np.stack([project_simplex(r)for r in P-grad/L])
        if np.max(abs(new-P))<1e-12:P=new;break
        P=new
    return P

def scramble(owner,ctx,facet,salt):
    _,body=owner.views();packets=[]
    for _,r in body._active.values():
        if r.context!=ctx:continue
        z=int(sha256(f'{salt}:{r.event}'.encode()).hexdigest()[:16],16)%3
        a=dict(r.after);a[facet]=tuple(float(j==z)for j in range(3));packets.append(paired(r.event,r.group,r.partition,r.left,r.predicate,r.right,dict(r.before),a,place=(r.scope,r.context,r.time),revision=r.revision+1))
    for i in range(0,len(packets),256):owner.revise(tuple(packets[i:i+256]),expected_digest=owner.digest())
    return len(packets)

def dist(count):
    p=np.asarray(count,float)+1/27
    return p/p.sum()

def panel(owner,Q,axes,part):
    return [(tuple(r.labels[FACETS.index(v)]for v in axes[:2]),r.labels[FACETS.index(axes[2])],r.entity)for r in observations(owner,Q,FACETS,part)]
def table(obs):
    c=Counter((k,z)for k,z,_ in obs);return {k:np.array([c[k,j]for j in range(3)],int)for k in KEYS}
def nll(p,y):return -math.log(max(1e-12,float(p[y])))
def lower(v):
    x=np.asarray(v,float);return float(x.mean()-1.96*x.std(ddof=1)/math.sqrt(len(x)))if len(x)>1 else float('-inf')
def metrics(pred,obs):
    loss=[nll(pred[k],z)for k,z,_ in obs];return dict(n=len(obs),nll=float(np.mean(loss)),top1=sum(int(np.argmax(pred[k])==z)for k,z,_ in obs),brier=float(np.mean([np.sum((pred[k]-np.eye(3)[z])**2)for k,z,_ in obs])))

def audit(seed,kind):
    M,C,U,H=source_fixture(seed+17000)
    # Discover triple only from source context0 FIT. No target-context missing
    # tuple or HELD data can influence factor topology.
    data=observations(M,C[0][0],FACETS,'fit');top=structure(np.asarray([r.labels for r in data]));tr=[a for a,s in top if len(a)==3];require(bool(tr),'no FIT triple')
    axes=tuple(FACETS[i]for i in tr[0]);ctx=1 if seed%2 else 2;context=f'context-{ctx}'
    if kind=='mixed':
        partial(M,context,axes[2],.35,seed+7);partial(U,context,axes[2],.35,seed+7)
    elif kind=='random':
        scramble(M,context,axes[2],seed+7);scramble(U,context,axes[2],seed+7)
    source=panel(M,C[0][0],axes,'fit');local_all=panel(M,C[ctx][0],axes,'fit')
    anchor_counts=table(source);anchor_prob={k:dist(v)for k,v in anchor_counts.items()}
    # A balanced missing transversal is chosen using only anchor FIT
    # posteriors, *not* target-context labels or HELD. All bridge rows then
    # have a chance to be observed; no hidden missing-class confound.
    options=[]
    for perm0 in itertools.permutations(range(3)):
        omitted=frozenset(enumerate(perm0))
        if len({int(anchor_prob[k].argmax())for k in omitted})==3:options.append(omitted)
    require(bool(options),'source-only class-balanced omission unavailable')
    MISS=min(options,key=lambda k:sha256(f'{seed}:{sorted(k)}'.encode()).hexdigest())
    local=[r for r in local_all if r[0]not in MISS]
    cal=[r for r in panel(M,C[ctx][1],axes,'validate')if r[0]not in MISS];held=[r for r in panel(U,H[ctx],axes,'validate')if r[0]in MISS]
    require(len(set(r[2]for r in source+local+cal+held))==len(source+local+cal+held),'source partitions disjoint')
    cs,cl=table(source),table(local);P={k:dist(v)for k,v in cs.items()}
    active=[k for k in KEYS if cl[k].sum()>0 and cs[k].sum()>0]
    require(not set(active)&MISS and len(active)>=4 and all(cs[k].sum()>0 for k in MISS),'strict missing local FIT strata')
    anchor_support={j:sum(int(cl[k].sum())for k in active if int(P[k].argmax())==j)for j in range(3)}
    require(min(anchor_support.values())>0,'unidentified transition row; no soft bridge admission')
    A=np.stack([P[k]for k in active]);B=np.stack([dist(cl[k])for k in active]);weights=np.array([cl[k].sum()for k in active]);op=learn_operator(A,B,weights)
    # Same six parameter transition degrees: empirical conditional counts per
    # most likely anchor class, versus soft least squares over source posterior.
    typed=np.zeros((3,3))
    for k in active:typed[int(P[k].argmax())]+=cl[k]
    typed=np.stack([dist(row)for row in typed])
    perm=max(itertools.permutations(range(3)),key=lambda p:sum(float(np.dot(P[k]@np.eye(3)[list(p)],cl[k]))for k in active));permutation=np.eye(3)[list(perm)]
    nearest={}
    for k in KEYS:
        if cl[k].sum()>0:nearest[k]=dist(cl[k]);continue
        md=min(sum(a!=b for a,b in zip(k,j))for j in active);nearest[k]=dist(sum(cl[j]for j in active if sum(a!=b for a,b in zip(k,j))==md))
    # Keep local observed facts untouched and only use the operator when an
    # inference from another context is necessary.
    pred={'soft_bridge':{k:np.clip(P[k]@op,1e-12,1)for k in KEYS},'typed_transition':{k:P[k]@typed for k in KEYS},'typed_permutation':{k:P[k]@permutation for k in KEYS},'nearest':nearest,'local_prior':{k:dist(cl[k])for k in KEYS},'pooled_anchor':P}
    for model in pred.values():
        for k,v in model.items():model[k]=np.asarray(v)/np.sum(v)
    # Source-disjoint CAL co-observed keys: distinguish actual contextual
    # operator gain from generic pooling. Conservative noninferiority to
    # local observed chart, plus improvement over uniform.
    guard={}
    for name,p in pred.items():
        delta=[nll(np.ones(3)/3,z)-nll(p[k],z)for k,z,_ in cal]
        against_local=[nll(nearest[k],z)-nll(p[k],z)for k,z,_ in cal]
        gain,noninf=lower(delta),lower(against_local)
        guard[name]=dict(uniform_gain_lower=gain,local_noninferiority_lower=noninf,admitted=bool(gain>0 and noninf>=-.1))
    return dict(seed=seed,kind=kind,axes=axes,context=ctx,topology=top,source_fit=len(source),local_fit=len(local),cal=len(cal),held=len(held),missing_keys=sorted(MISS),anchor_support=anchor_support,operator=op.tolist(),typed=typed.tolist(),permutation=perm,guard=guard,held_metrics={k:metrics(p,held)for k,p in pred.items()},predictions={name:[dict(key=k,p=p[k].tolist())for k in sorted(MISS)]for name,p in pred.items()},source_owner=M.digest(),held_owner=U.digest(),native_ticks_added=0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (11511,11513,11519,11521,11527,11531):
        for kind in ('deterministic','mixed','random'):
            try:r=audit(seed,kind)
            except Exception as e:r=dict(seed=seed,kind=kind,error=type(e).__name__+': '+str(e))
            rows.append(r);a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,kind,r.get('guard',{}).get('soft_bridge',r.get('error')),flush=True)
