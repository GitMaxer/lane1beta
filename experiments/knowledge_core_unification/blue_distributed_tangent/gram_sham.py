"""Wave15C stronger causal control for future native M readout tests.

Construct a single orthogonal sham that fixes the entire frozen cue subspace.
Then P_x R == R P_x for every cue x, so matched-norm/angle fusion also preserves
the complete stimulus Gram matrix across A/B, sources, and query cues. This
tests orientation relative to the reader, not changed pairwise geometry.
If the cue span leaves too little complement, abstain; no native hooks here.
"""
import numpy as np
from ..hkb.contract import require

def compile_sham(cues,seed,*,min_complement=8):
    cues=np.asarray(cues,dtype=float)
    require(cues.ndim==2 and cues.shape[1]==64 and 0<len(cues)<=4096
            and np.isfinite(cues).all()
            and type(seed)is int and 0<=seed<2**32 and type(min_complement)is int
            and 1<=min_complement<=63,"finite frozen 64D cue panel")
    with np.errstate(over='ignore',invalid='ignore'):
        norms=np.linalg.norm(cues,axis=1)
    require(np.isfinite(norms).all() and np.min(norms)>1e-12,"finite nonzero cue norms")
    directions=cues/norms[:,None]
    u,s,_=np.linalg.svd(directions.T,full_matrices=True)
    rank=int(np.count_nonzero(s>1e-10*s[0]));dim=64-rank
    if dim<min_complement:return None
    fixed=u[:,:rank];other=u[:,rank:]
    rng=np.random.default_rng(seed);q,r=np.linalg.qr(rng.standard_normal((dim,dim)))
    q=q*np.where(np.diag(r)>=0,1.,-1.)
    rotation=fixed@fixed.T+other@q@other.T
    require(np.max(np.abs(rotation.T@rotation-np.eye(64)))<1e-10
            and np.max(np.abs(directions@rotation.T-directions))<1e-9,"sham geometry")
    return rotation,rank,dim

def unit(x):
    norm=np.linalg.norm(x)
    require(np.isfinite(norm) and norm>1e-12,"nonzero finite direction")
    return x/norm
def interact(x,z,g=.35):
    """Same fixed-angle/norm intervention formula as Wave15C."""
    require(type(g) is float and 0<=g<1,"gain")
    u=unit(x)
    if g==0:return np.array(x,dtype=float,copy=True)
    v=z-float(z@u)*u
    return (np.sqrt(1-g*g)*u+g*unit(v))*np.linalg.norm(x)
def panel(cues,codes,seed,g=.75):
    r=compile_sham(cues,seed)
    if r is None:return None
    rotation,rank,dim=r
    cues=np.asarray(cues,dtype=float);codes=np.asarray(codes,dtype=float)
    base=np.array([interact(x,z,g) for x in cues for z in codes])
    sham=np.array([interact(x,rotation@z,g) for x in cues for z in codes])
    # Wave15C-style fixed signed permutation then independent projection.
    rng=np.random.default_rng(seed+73411);perm=rng.permutation(64);sign=rng.choice((-1.,1.),64)
    old=np.array([interact(x,z[perm]*sign,g) for x in cues for z in codes])
    def metrics(x):
        return dict(gram_error=float(np.max(abs(base@base.T-x@x.T))),
                    norm_error=float(np.max(abs(np.linalg.norm(base,axis=1)-np.linalg.norm(x,axis=1)))),
                    mean_direction_change=float(np.mean(np.linalg.norm(base-x,axis=1))))
    return dict(rank=rank,complement=dim,stimuli=len(base),isometric=metrics(sham),permutation=metrics(old))
