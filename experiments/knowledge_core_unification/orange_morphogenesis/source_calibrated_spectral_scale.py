"""M386 source-qualified optional spectral coordinate scaling.
FIT singular values + independent CAL-A/B consistency choose a fixed exponent.
No human labels, no factual admission, no modification of base corpus field.
Withdrawing a CAL source invalidates only this derived scaling, not base FIT.
Fresh training basis required; cold archive of unscaled basis is unchanged.
"""
from hashlib import sha256
from threading import RLock
import numpy as np
from scipy import sparse
from .observed_projection_basis import ObservedProjectionBasis,ProjectionQualifiedContext
from .corpus_context_bank import ContextBank,Packet,PackedPacket,contribution,packet_content_pin
from .corpus_ppmi_primitives import local_ppmi
from .knowledge_numeric_primitives import digest_array,frozen
class SourceCalibratedSpectralScale:
    def __init__(self,basis,prior,cal_a,cal_b,*,expected_basis,seed=386,min_row=5):
        if type(basis)is not ObservedProjectionBasis or type(seed)is not int or type(min_row)is not int or min_row<1:raise ValueError('fresh FIT basis and bounded CAL')
        p=np.asarray(prior,dtype=np.float64)
        with basis._lock:
            if not basis.current(expected_basis) or not hasattr(basis,'_singular_values')or not hasattr(basis,'_source_content')or digest_array(p)!=basis._prior_pin:raise ValueError('current newly trained geometry and prior')
            mat=basis.matrix(expected_pin=expected_basis);values=basis._singular_values
            if type(mat)is not np.ndarray or values.shape!=(mat.shape[1],)or not np.isfinite(values).all()or values[0]<=0 or np.any(values<0):raise ValueError('current spectral values')
            self.basis=basis;self._basis=expected_basis;self._prior_pin=basis._prior_pin;self._sources={};self._source_content={};n=len(p);counts=[];fit_content=set(basis._source_content.values());seen_content=set();radius=basis.policy[2];shift=basis.policy[3]
            for group,packets in enumerate((cal_a,cal_b)):
                m=sparse.csr_matrix((n,n),dtype=np.int64);pending=m.copy();num=0
                for i,x in enumerate(packets):
                    if type(x)not in (Packet,PackedPacket)or x.source in basis._sources or x.source in self._sources:raise ValueError('independent CAL source identity')
                    cp=packet_content_pin(x)
                    if cp in fit_content or cp in seen_content:raise ValueError('independent CAL token content required')
                    seen_content.add(cp);self._source_content[x.source]=cp
                    pending+=contribution(x,n,radius);self._sources[x.source]=(group,x.pin);num+=1
                    if (i+1)%32==0:m+=pending;pending=sparse.csr_matrix(m.shape,dtype=np.int64)
                if not num:raise ValueError('nonempty independent CAL groups')
                m+=pending;counts.append(m)
            ca,cb=(np.asarray(m.sum(1)).ravel()for m in counts);elig=np.flatnonzero((ca>=min_row)&(cb>=min_row));freq=ca+cb;elig=elig[np.argsort(freq[elig],kind='stable')];r=np.random.default_rng(seed);left=[];right=[]
            for g in np.array_split(elig,max(1,len(elig)//32)):
                if len(g)<2:continue
                order=r.permutation(g);left.extend(order);right.extend(np.roll(order,1))
            if len(left)<2:raise ValueError('independent CAL overlap required')
            u,v=np.asarray(left),np.asarray(right);A=local_ppmi(counts[0],p,shift)@mat;B=local_ppmi(counts[1],p,shift)@mat;s=values/values[0]
            def norm(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
            scores=[]
            for power in (0.,.5,1.,2.):
                w=s**power;aa=norm(A*w);bb=norm(B*w);score=float(np.mean(np.sum(aa[u]*bb[u],axis=1)-np.sum(aa[u]*bb[v],axis=1)));scores.append((power,score))
            self.power=max(scores,key=lambda z:z[1])[0];self.scores=tuple(scores);self.cal_rows=len(u);self._weights=frozen(s**self.power);self._lock=RLock();self._retired=set();self._generation=0;self._geometry=sha256(repr(('spectral-source-cal-v1',expected_basis,basis._prior_pin,digest_array(values),digest_array(self._weights),self.power,self.scores,min_row,seed,tuple(sorted(self._sources.items())))).encode()).hexdigest();self._pin=self._make_pin()
    def _make_pin(self):return sha256(repr((self._geometry,self._generation,tuple(sorted(self._retired)))).encode()).hexdigest()
    def pin(self):
        with self._lock:return self._pin
    def current(self,p):
        with self.basis._lock,self._lock:return p==self._pin and not self._retired and self.basis.current(self._basis)
    def withdraw(self,source,*,expected_scale,expected_source):
        with self.basis._lock,self._lock:
            if not self.current(expected_scale)or source not in self._sources or self._sources[source][1]!=expected_source:raise ValueError('current CAL source required')
            self._retired.add(source);self._generation+=1;self._pin=self._make_pin();return self._pin
class ScaledProjectionLease:
    def __init__(self,scale,bank,*,expected_scale,expected_bank):
        if type(scale)is not SourceCalibratedSpectralScale or type(bank)is not ContextBank:raise ValueError('bounded derived spectral scale')
        with scale.basis._lock,scale._lock,bank._lock:
            if not scale.current(expected_scale)or bank.pin()!=expected_bank or set(scale._sources)&(set(bank._support)|set(bank._fit)):raise ValueError('current independent CAL/support required')
            if set(scale._source_content.values())&set(bank._content_pins.values()):raise ValueError('independent CAL/support token content required')
            self.scale=scale;self.bank=bank;self._scale=expected_scale;self._bank=expected_bank;self._base=ProjectionQualifiedContext(scale.basis,bank,expected_basis=scale._basis,expected_bank=expected_bank)
    def read(self,cue,*,expected_scale,expected_bank):
        """Return (original current corpus receipt, derived scaled field, scale pin).
        The receipt attests the underlying unscaled field, not a new observed fact.
        """
        with self.scale.basis._lock,self.scale._lock,self.bank._lock:
            if expected_scale!=self._scale or expected_bank!=self._bank or not self.scale.current(expected_scale)or self.bank.pin()!=expected_bank:return None
            x=self._base.read(cue,expected_basis=self.scale._basis,expected_bank=expected_bank)
            return None if x is None else (x[0],frozen(x[1]*self.scale._weights),expected_scale)
