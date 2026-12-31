"""M397: FIT-only channel-specific graph strength from gradient energy.
For each measured channel, project centered complete action residuals into
the directed incidence range. The isotropic residual has expected fraction
rank(B)/E; only excess above that baseline is assigned to the graph prior.
A finite sample estimate/inductive bias, not proof of conservative dynamics.
No source observations besides FIT are accessed.
"""
import numpy as np
from .transition_graph_prior import HAPT_EDGES,transition_prior
from .conditional_observer_geometry import ACTIONS,MeasuredDelta
from .knowledge_numeric_primitives import frozen

def _incidence(edges):
    # Reuse full topology validation.
    transition_prior(edges,strength=0.)
    lookup={a:(s,t)for a,s,t in edges};nodes=sorted({v for _,s,t in edges for v in (s,t)});B=np.zeros((6,3),float)
    for i,a in enumerate(ACTIONS):
        s,t=lookup[a];B[i,nodes.index(s)]=-1.;B[i,nodes.index(t)]=1.
    return B

def learned_strength(fit,edges=HAPT_EDGES):
    B=_incidence(edges);P=B@np.linalg.pinv(B);rank=np.linalg.matrix_rank(B);groups={};source=set();content=set()
    for p in fit:
        if type(p)is not MeasuredDelta:raise ValueError('explicit FIT measurement')
        p.validate()
        if p.source in source or p.content in content or p.action in groups.setdefault(p.group,{}):raise ValueError('unique FIT source/group/content')
        groups[p.group][p.action]=p;source.add(p.source);content.add(p.content)
    if len(groups)<3 or any(set(g)!=set(ACTIONS)for g in groups.values()):raise ValueError('complete independent FIT profiles')
    X=np.asarray([[g[a].values for a in ACTIONS]for _,g in sorted(groups.items())],dtype=np.float64);X-=X.mean(0)
    proj=np.einsum('ab,nbc->nac',P,X);total=np.sum(X*X,axis=(0,1));gradient=np.sum(proj*proj,axis=(0,1));fraction=np.divide(gradient,total,out=np.zeros(6),where=total>1e-14)
    strength=np.clip((fraction-rank/6)/(1-rank/6),0.,1.)
    return frozen(strength),frozen(fraction)

def channel_prior(edges,strength):
    B=_incidence(edges);w=np.asarray(strength,dtype=np.float64)
    if w.shape!=(6,)or not np.isfinite(w).all()or np.any(w<0)or np.any(w>1):raise ValueError('bounded channel strength')
    R=np.eye(36)
    G=B@B.T/2.
    for c in range(6):
        ix=np.arange(6)*6+c;R[np.ix_(ix,ix)]=(1-w[c])*np.eye(6)+w[c]*G
    np.fill_diagonal(R,1.)
    return frozen(R)

def permuted_channel_prior(seed,strength):
    rng=np.random.default_rng(seed);gold=channel_prior(HAPT_EDGES,strength)
    if np.array_equal(gold,np.eye(36)):return gold
    for _ in range(100):
        p=rng.permutation(6);wrong=tuple((a,*HAPT_EDGES[int(j)][1:])for a,j in zip(ACTIONS,p));candidate=channel_prior(wrong,strength)
        if not np.array_equal(candidate,gold):return candidate
    raise RuntimeError('failed matched graph permutation')
