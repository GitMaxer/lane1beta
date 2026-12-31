"""M396: explicit directed-state graph as a conditional geometry prior.

A directed edge is a measured transition with externally supplied endpoint
annotations. The incidence Gram matrix expresses potential-difference
correlation (reverse edge -1, adjacent edges +/-1/2 for equal node scale).
Not every observation is an exact gradient: a diagonal residual component
keeps cycles, sensor variation and model misspecification possible.
This represents a mathematical prior, not an observed fact or inferred
authenticity of an action identity. No training on HELD.
"""
import numpy as np
from .active_observer_context import ACTIONS
from .knowledge_numeric_primitives import frozen

HAPT_EDGES=((7,5,4),(8,4,5),(9,4,6),(10,6,4),(11,5,6),(12,6,5))
def transition_prior(edges,*,strength=.5):
    rows=tuple(edges)
    if type(strength)is not float or not 0<=strength<=1 or len(rows)!=6 or any(type(x)is not tuple or len(x)!=3 or any(type(v)is not int for v in x)or x[1]==x[2] for x in rows):raise ValueError('explicit directed graph')
    lookup={a:(s,t)for a,s,t in rows};nodes=sorted({v for _,s,t in rows for v in (s,t)})
    if set(lookup)!=set(ACTIONS) or len(nodes)!=3 or set(lookup.values())!={(s,t)for s in nodes for t in nodes if s!=t}:raise ValueError('complete three-state directed transition inventory')
    B=np.zeros((6,3),dtype=np.float64)
    for i,a in enumerate(ACTIONS):
        s,t=lookup[a];B[i,nodes.index(s)]=-1.;B[i,nodes.index(t)]=1.
    R=(1-strength)*np.eye(6)+strength*(B@B.T)/2.
    return frozen(np.kron(R,np.eye(6)))

def permuted_prior(seed,*,strength=.5):
    """Fixed independently chosen incorrect graph identity, equal spectrum."""
    rng=np.random.default_rng(seed);gold=transition_prior(HAPT_EDGES,strength=strength)
    if strength==0:return gold
    for _ in range(100):
        p=rng.permutation(6);wrong=tuple((a,*HAPT_EDGES[int(j)][1:])for a,j in zip(ACTIONS,p));candidate=transition_prior(wrong,strength=strength)
        if not np.array_equal(candidate,gold):return candidate
    raise RuntimeError('failed matched graph permutation')
