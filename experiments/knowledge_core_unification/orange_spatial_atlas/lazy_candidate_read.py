"""A30 bounded-memory full-vocabulary numerical competition.
No source gate or target IDs in scorer; near-tie is explicit.
"""
from dataclasses import dataclass
import numpy as np
from .lazy_phase_source import CanonicalPhaseSource
from .role_binding import RoleBinding

@dataclass(frozen=True)
class CandidateResult:
    winner:np.ndarray
    score:np.ndarray
    margin:np.ndarray
    unique:np.ndarray


def _unit(a):
    v=np.asarray(a,dtype=np.float32);return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)

def stream_top(source,queries,*,width=512,chunk=1024,tol=1e-6,direct_prefix=False):
    if type(direct_prefix)is not bool or type(source)is not CanonicalPhaseSource or type(width)is not int or width not in (64,256,512)or width>source.width*2 or type(chunk)is not int or not 1<=chunk<=4096 or not np.isfinite(tol)or tol<0:
        raise ValueError("bounded source, width, chunk and ambiguity tolerance")
    z=np.asarray(queries,dtype=float)
    if z.ndim!=2 or len(z)==0 or len(z)>1024 or z.shape[1]!=width or not np.isfinite(z).all()or np.any(np.linalg.norm(z,axis=1)<=1e-12):raise ValueError("finite nonzero query matrix")
    q=_unit(z);best=np.full(len(q),-np.inf,dtype=np.float32);second=best.copy();winner=np.full(len(q),-1,dtype=np.int64)
    for start in range(0,source.vocab_size,chunk):
        ids=np.arange(start,min(start+chunk,source.vocab_size));p=source.rows(ids,view_width=width) if direct_prefix else source.rows(ids)[...,:width//2]
        table=_unit(RoleBinding.real(p));s=q@table.T
        local=s.argmax(1);v=s[np.arange(len(s)),local]
        runner=np.partition(s,-2,axis=1)[:,-2] if len(ids)>1 else np.full(len(q),-np.inf,dtype=np.float32)
        # earliest index on exact tie, without dropping runner.
        improved=v>best
        second=np.where(improved,np.maximum(best,runner),np.maximum(second,v))
        winner=np.where(improved,start+local,winner);best=np.maximum(best,v)
    margin=best-second
    return CandidateResult(winner,best,margin,margin>tol)


def dense_top(table,queries,*,tol=1e-6):
    t=_unit(table);q=_unit(queries);s=q@t.T
    i=s.argmax(1);v=s[np.arange(len(s)),i];runner=np.partition(s,-2,axis=1)[:,-2]
    return CandidateResult(i,v,v-runner,v-runner>tol)
