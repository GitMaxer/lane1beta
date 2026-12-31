"""Bounded exact candidate-only score path, no full Python score materialization."""
from dataclasses import dataclass,field
from types import MappingProxyType
from hashlib import sha256
import numpy as np
from ..purple_vsa2_context_sense_p124.sense import SenseMemory,_pin
CHUNK=128

def digest_scores(scores):
    h=sha256()
    for r in scores:
        h.update(b'0' if r is None else b'1'+np.asarray(r,dtype='<i2').tobytes())
    return h.hexdigest()
@dataclass(frozen=True)
class SupportIndex:
    memory:SenseMemory
    _rows:object=field(init=False,repr=False,compare=False)
    def __post_init__(self):
        if type(self.memory) is not SenseMemory:raise ValueError('typed immutable support memory')
        idx={}
        for i,r in enumerate(self.memory.rows):idx.setdefault((r.lexical,r.domain),[]).append(i)
        object.__setattr__(self,'_rows',MappingProxyType({k:tuple(v) for k,v in idx.items()}))
    def support(self,k):
        choices={}
        for i in self._rows.get(k,()):
            r=self.memory.rows[i];choices.setdefault(r.sense,set()).add(r.group)
        if len(choices)>1:return 'conflict',None
        if not choices:return 'unknown_sense',None
        label,g=next(iter(choices.items()));return ('qualified',label) if len(g)>=2 else ('insufficient_support',None)
@dataclass(frozen=True)
class Decision:
    base:object
    _support:SupportIndex=field(init=False,repr=False,compare=False)
    def __post_init__(self):object.__setattr__(self,'_support',SupportIndex(self.base.page.memory))
    @property
    def page(self):return self.base.page
    @property
    def labels(self):return self.base.labels
    @property
    def _index(self):return self.base._index
    @property
    def pin(self):return _pin(('P185',self.base.pin,'decision128'))
    def decode(self):return self.base.decode()
    def read_batch(self,keys,*,expected_page,expected_code,receipt=False):
        p=self.page
        if expected_page!=p.pin or expected_code!=self.pin:raise ValueError('stale optimized codebook')
        c=self.decode();matrix=c[[self._index['sense',s] for s in self.labels]].T.astype(np.float32);out=[];h=sha256() if receipt else None;peak=0;scored=0
        for off in range(0,len(keys),CHUNK):
            chunk=keys[off:off+CHUNK];z=[];ix=[];prior=[None]*len(chunk);truths={}
            for i,k in enumerate(chunk):
                a,b=k;st,t=self._support.support(k)
                if st!='qualified':prior[i]=(st,None);continue
                j=p._index.get(k)
                if j is None:prior[i]=('unknown_sense',None);continue
                v=p.pages[j].vector
                if np.max(np.abs(v))>p.cap:raise ValueError('exact FP32 bound')
                z.append(v.astype(np.float32)*c[self._index[p.lexkey(k)]]*c[self._index['domain',b]])
                ix.append(i);truths[i]=t
            ints=None
            if z:
                vals=np.stack(z)@matrix;peak=max(peak,vals.nbytes);scored+=vals.size
                if not np.isfinite(vals).all() or np.max(np.abs(vals))>p.cap*p.width or not np.array_equal(vals,np.rint(vals)):raise ValueError('non-exact bounded score')
                n=vals.shape[1];best=n-1-np.argmax(vals[:,::-1],axis=1);top=vals[np.arange(len(vals)),best];second=np.partition(vals,n-2,axis=1)[:,n-2] if n>1 else None
                for k,i in enumerate(ix):
                    label=self.labels[int(best[k])];prior[i]=('candidate_only',label) if top[k]>=p.width//2 and (second is None or top[k]-second[k]>=p.width//4) and label==truths[i] else ('interference',None)
                if h is not None:ints=vals.astype('<i2')
            if h is not None:
                pos={i:k for k,i in enumerate(ix)}
                for i in range(len(chunk)):h.update(b'0' if i not in pos else b'1'+ints[pos[i]].tobytes())
            out.extend(prior)
        return tuple(out),dict(score_sha=h.hexdigest() if h is not None else None,scored=scored,peak_score_matrix_bytes=peak)
