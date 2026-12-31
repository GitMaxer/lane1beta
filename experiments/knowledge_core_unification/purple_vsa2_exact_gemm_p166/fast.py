"""CPU exact integer score acceleration via bounded float32 GEMM."""
from dataclasses import dataclass
import numpy as np
from ..purple_vsa2_context_sense_p124.sense import _pin
@dataclass(frozen=True)
class Fast:
    base:object
    @property
    def page(self):return self.base.page
    @property
    def labels(self):return self.base.labels
    @property
    def _index(self):return self.base._index
    @property
    def pin(self):return _pin(('P166',self.base.pin,'exact-fp32-cpu'))
    def decode(self):return self.base.decode()
    def read_batch(self,keys,*,expected_page,expected_code):
        p=self.page
        if expected_page!=p.pin or expected_code!=self.pin:raise ValueError('stale optimized codebook')
        c=self.decode();matrix=c[[self._index['sense',s] for s in self.labels]].T.astype(np.float32)
        z=[];ix=[];out=[None]*len(keys);scores=[None]*len(keys);truths={}
        for i,(a,b) in enumerate(keys):
            st,t=p.memory.support(a,b)
            if st!='qualified':out[i]=(st,None);continue
            j=p._index.get((a,b))
            if j is None:out[i]=('unknown_sense',None);continue
            v=p.pages[j].vector
            if np.max(np.abs(v))>8:raise ValueError('exact FP32 bound')
            z.append(v.astype(np.float32)*c[self._index['lexical',a]]*c[self._index['domain',b]])
            ix.append(i);truths[i]=t
        if z:
            vals=np.stack(z)@matrix
            if not np.isfinite(vals).all() or np.max(np.abs(vals))>4096 or not np.array_equal(vals,np.rint(vals)):raise ValueError('non-exact bounded score')
            # Lexical labels are ascending; choose highest index on equal scores.
            n=vals.shape[1];best=n-1-np.argmax(vals[:,::-1],axis=1);top=vals[np.arange(len(vals)),best];second=np.partition(vals,n-2,axis=1)[:,n-2] if n>1 else None
            ints=vals.astype(np.int16)
            for k,i in enumerate(ix):
                label=self.labels[int(best[k])];scores[i]=tuple(map(int,ints[k]));out[i]=('candidate_only',label) if top[k]>=p.width//2 and (second is None or top[k]-second[k]>=p.width//4) and label==truths[i] else ('interference',None)
        return tuple(out),tuple(scores)
