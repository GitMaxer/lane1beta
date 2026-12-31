"""M379 FIT-source pinned learned bipolar corpus projection.
Training uses actual independent observed FIT packets, pinned context prior;
no human audit labels. Context receiver remains guarded by current learned
basis source pin; withdrawal disables guarded reads pending re-fit.
Research training dependency sklearn deliberately outside minimal runtime.
"""
from hashlib import sha256
from threading import RLock
import numpy as np
from scipy import sparse
from .corpus_context_bank import ContextBank,Packet,PackedPacket,contribution,packet_content_pin
from .corpus_ppmi_primitives import local_ppmi
from .knowledge_numeric_primitives import digest_array,frozen
from .packed_context_projection import projection_digest
class ObservedProjectionBasis:
    def __init__(self,prior,fit_packets,*,width=256,radius=3,shift=1.,seed=379):
        from sklearn.decomposition import TruncatedSVD
        p=np.asarray(prior,dtype=np.float64)
        if p.ndim!=1 or not np.isfinite(p).all() or np.any(p<=0) or type(width)is not int or not 1<=width<len(p) or type(radius)is not int or type(seed)is not int or not 1<=radius<=8 or not np.isfinite(shift) or not 0<=shift<=16:raise ValueError('bounded observed FIT projection')
        self._lock=RLock();self._sources={};self._source_content={};seen_content=set();self._retired=set();self._blocked=False;self._generation=0;n=len(p);counts=sparse.csr_matrix((n,n),dtype=np.int64);pending=counts.copy()
        for i,x in enumerate(fit_packets):
            if type(x) not in (Packet,PackedPacket) or x.source in self._sources:raise ValueError('independent observed projection FIT source')
            # Preserve a second, name-independent content receipt for fresh
            # calibration. Archive v1 pins remain unchanged and legacy cold
            # restores do not claim independent fresh CAL.
            cp=packet_content_pin(x)
            if cp in seen_content:raise ValueError('independent observed projection FIT token content')
            seen_content.add(cp)
            pending+=contribution(x,n,radius);self._sources[x.source]=x.pin;self._source_content[x.source]=cp
            if (i+1)%32==0:counts+=pending;pending=sparse.csr_matrix(counts.shape,dtype=np.int64)
        counts+=pending
        if not self._sources or not counts.nnz:raise ValueError('observed projection FIT required')
        z=local_ppmi(counts,p,shift);
        if not z.nnz or not np.any(z.data!=0):raise ValueError('nonzero observed FIT PPMI required')
        svd=TruncatedSVD(n_components=width,n_iter=3,random_state=seed);svd.fit(z);spectral=svd.components_.T.copy();self._singular_values=frozen(svd.singular_values_.astype(np.float64));self._matrix=frozen(np.where(spectral>=np.median(spectral,axis=0,keepdims=True),1.,-1.));self._prior_pin=digest_array(p);self._policy=('FIT-bipolar-spectral-v1',width,radius,float(shift),seed);self._geometry=sha256(repr((self.policy,self._prior_pin,digest_array(self._matrix),tuple(sorted(self._sources.items())))).encode()).hexdigest();self._pin=self._make_pin()
    @property
    def policy(self):return self._policy
    def _make_pin(self):return sha256(repr((self._geometry,self._generation,tuple(sorted(self._retired)),self._blocked)).encode()).hexdigest()
    def pin(self):
        with self._lock:return self._pin
    def current(self,p):return p==self._pin and not self._blocked
    def matrix(self,*,expected_pin):
        with self._lock:return self._matrix if self.current(expected_pin) else None
    def withdraw(self,source,*,expected_pin,expected_source):
        with self._lock:
            if not self.current(expected_pin) or self._sources.get(source)!=expected_source:raise ValueError('current learned FIT source required')
            self._retired.add(source);self._blocked=True;self._generation+=1;self._pin=self._make_pin();return self._pin
class ProjectionQualifiedContext:
    """Trusted consumer wrapper, no hostile same-process bypass guarantee."""
    def __init__(self,basis,bank,*,expected_basis,expected_bank):
        if type(basis)is not ObservedProjectionBasis or type(bank)is not ContextBank:raise ValueError('current learned basis and corpus')
        with basis._lock,bank._lock:
            if not basis.current(expected_basis) or bank.pin()!=expected_bank or projection_digest(bank._projection)!=projection_digest(basis._matrix) or digest_array(bank._prior)!=basis._prior_pin:raise ValueError('pinned learned projection differs')
            if set(basis._sources)&(set(bank._support)|set(bank._fit)):raise ValueError('projection FIT/support/reference source identities must be disjoint')
            # Fresh bases retain exact content fingerprints; v1 cold archives
            # retain names and source pins only, so do not claim new raw dedup.
            if hasattr(basis,'_source_content') and set(basis._source_content.values())&set(bank._content_pins.values()):raise ValueError('projection FIT/support/reference token content must be disjoint')
            self.basis=basis;self.bank=bank;self._basis=expected_basis;self._bank=expected_bank
    def read(self,cue,*,expected_basis,expected_bank):
        with self.basis._lock,self.bank._lock:
            if expected_basis!=self._basis or not self.basis.current(expected_basis) or expected_bank!=self._bank or self.bank.pin()!=expected_bank:return None
            r=self.bank.admit_prepared(cue,expected_pin=expected_bank)
            if r is None:return None
            v=self.bank.resolve_prefix_prepared(r,cue,self.bank.projection_width(),expected_pin=expected_bank)
            return None if v is None else (r,frozen(v))
