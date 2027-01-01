"""Detached exact native Gram+ordinary full factor; no source authority changes.
Native full/changed-row integer matrix, Python exact envelope and digest,
original rank/condition and integer-lattice proof. Explicit Python fallback.
"""
from collections import Counter
from threading import get_ident
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import IntegerCache,Layout,Factor,Forward,Inverse,work_model
from ..purple_shared_basis_jan01.codec import layout_key
from ..purple_compact_walsh_jan01.walsh import PairCache
from ..purple_incremental_factor_jan01.factor import Bounds,full
from ..purple_derived_gram_jan01.cache import Cache as Prior,Pool as PriorPool,GuardedPair,MAX_EDIT
from ..purple_derived_gram_jan01.gram import Proof,issue,direct_gram
from ..purple_adaptive_lu_jan01.lu import RowCache
from ..purple_pooled_geometry_jan01.pool import CheapDemand,TOTAL,WORK,META,DEMAND
from .kernel import full_native,derived_native,status
MODES=('native_full','native_derived','native_adaptive')
class CheckedInverse:
    def __init__(self,f,b,z,cache):self.f=f;self.b=b;self.z=z;self.cache=cache
    def __matmul__(self,raw):
        try:return Inverse(self.f,self.cache)@raw
        except (ValueError,TypeError,np.linalg.LinAlgError,OverflowError):
            c=self.cache;c.manager.guard();c.stats['proof_fallback']+=1;t=perf_counter_ns();l=self.f.layout;need=2*work_model(l);require(need<=c.work,'independent proof fallback work');c.stats['proof_fallback_work_peak']=max(c.stats['proof_fallback_work_peak'],need);G=direct_gram(l)if len(l.keys)==1 else l.gram(PairCache(0));f,b=full(l,G);z=issue(f,b,G);c.replace(l.signature,f,b,z);c.stats['proof_fallback_ns']+=perf_counter_ns()-t;return Inverse(f,c)@raw
class Cache(Prior):
    def __init__(self,budget,pair_budget,work,mode='native_full',eligible=(),max_edit=MAX_EDIT,strict_audit=False):
        require(mode in MODES and type(strict_audit)is bool,'explicit native Gram mode');self.strict_audit=strict_audit;super().__init__(budget,pair_budget,work,'full'if mode=='native_full'else'derived_full',False,max_edit,eligible);self.mode=mode
    def audit_native(self,G,l):
        if self.strict_audit:
            t=perf_counter_ns();independent=l.gram(PairCache(0));self.stats['strict_audit_ns']+=perf_counter_ns()-t
            if not np.array_equal(G,independent):self.stats['strict_mismatch']+=1;raise ValueError('independent exact Python Gram mismatch')
            self.stats['strict_audits']+=1
    def full_gram(self,l):
        t=perf_counter_ns();backend='native_full'
        if len(l.keys)==1:G=direct_gram(l);backend='analytic';self.stats['analytic_full_gram']+=1
        else:
            self.stats['native_full_attempts']+=1
            try:
                G,info=full_native(l);self.audit_native(G,l);self.stats['native_full_success']+=1
                for k,v in info.items():
                    if k=='native_work':self.stats['native_work_peak']=max(self.stats['native_work_peak'],v)
                    else:self.stats['full_'+k]+=v
            except (ValueError,TypeError,AttributeError,OSError,OverflowError):
                self.stats['native_full_refused']+=1;G=l.gram(self.pairs);backend='python_full';self.stats['python_full_fallback']+=1
        self.stats['full_gram_ns']+=perf_counter_ns()-t;self.stats['full_gram_builds']+=1;return G,backend
    def get(self,ss,w,seed):
        self.manager.guard();k=layout_key(ss,w,seed);f=self.entries.pop(k,None);b=self.bounds.get(k);z=self.grams.get(k)
        if f is not None:
            if type(z)is Proof and z.valid(f,b)and f.layout.signature==k:
                self.entries[k]=f;self.bounds.move_to_end(k);self.grams.move_to_end(k);self.stats['hits']+=1;return Forward(f.layout,self),CheckedInverse(f,b,z,self),f.condition
            self.bytes-=f.bytes();self.bounds.pop(k,None);self.grams.pop(k,None);self.stats['invalid']+=1
        l=Layout.from_slots(ss,w,seed);work=work_model(l);require(work<=self.work,'same integer work cap');self.stats['peak_work']=max(self.stats['peak_work'],work);t=perf_counter_ns();old=self.choose(l)if self.mode!='native_full'and len(l.keys)>1 and(self.mode!='native_adaptive'or any(w==l.width for w,_ in self.eligible))else None;G=None;kind='full';parent=b'';backend=None;use=False
        if old is not None:
            m=old[-1];phase='delete'if m[3]and not m[4]else'restore'if m[4]and not m[3]else'mixed';use=self.mode=='native_derived'or(self.mode=='native_adaptive'and (l.width,phase)in self.eligible)
            if not use:self.stats['dev_skip']+=1
        if use:
            _,prev,pb,pz,m=old;rr=max(prev.layout.r,l.r);need=work+8*(6*rr*rr+8*rr*(len(m[3])+len(m[4])))+65536;self.stats['derive_attempts']+=1;self.stats['derive_work_peak']=max(self.stats['derive_work_peak'],need);td=perf_counter_ns()
            try:
                require(need<=self.work,'native derive transient cap');G,info=derived_native(prev,pb,pz,l,m);self.audit_native(G,l);kind='derived';parent=pz.gram_sha;backend='native_derived';self.stats['derive_success']+=1
                for field,v in info.items():
                    if field=='native_work':self.stats['native_work_peak']=max(self.stats['native_work_peak'],v)
                    else:self.stats[field]+=v
            except (ValueError,TypeError,AttributeError,OSError,OverflowError,np.linalg.LinAlgError):self.stats['derive_refused']+=1;G=None;kind='full';parent=b''
            self.stats['derive_ns']+=perf_counter_ns()-td
        if G is None:
            G,backend=self.full_gram(l)
            if use:self.stats['derive_full_fallback']+=1
        tf=perf_counter_ns()
        try:f,b=full(l,G)
        except (ValueError,np.linalg.LinAlgError):self.stats['condition_refused']+=1;raise
        self.stats['full_builds']+=1;self.stats['full_ns']+=perf_counter_ns()-tf;td=perf_counter_ns();z=issue(f,b,G,kind,parent);self.stats['digest_issue_ns']+=perf_counter_ns()-td
        if backend.startswith('native'):
            self.stats['native_issued']+=1
            if kind=='derived':self.stats['derived_issued']+=1
            if self.observer is not None:
                ta=perf_counter_ns();self.observer(ss,l,z,backend);self.stats['observer_ns']+=perf_counter_ns()-ta
        self.stats['builds']+=1;self.stats['factor_ns']+=perf_counter_ns()-t;self.store(k,f,b,z);return Forward(l,self),CheckedInverse(f,b,z,self),f.condition
    def accounting(self):return super().accounting()|dict(native_library=status(),strict_audit=self.strict_audit)
class Pool(PriorPool):
    def __init__(self,gate,mode='native_full',eligible=(),max_edit=MAX_EDIT,strict_audit=False):
        original=gate.cache;require(type(original)is IntegerCache and original.budget==TOTAL and original.work==WORK,'same exact source geometry budget');self.opened=True;self.thread=get_ident();self.retired=False;self.reason='';self.calls=0;self.maps=[];self.last_actual=0;self.total=TOTAL;self.stats=Counter();self.rows=RowCache(0);self.demand=CheapDemand();c=Cache(original.budget,original.pairs.budget,original.work,mode,eligible,max_edit,strict_audit);p=GuardedPair(original.pairs.budget);c.pairs=p;c.manager=p.manager=self;c.entries=self.make(c,'factor');p.entries=self.make(p,'pair');self.rows.rows=self.make(self.rows,'row');self.demand.rows=self.make(self.demand,'demand');gate.cache=c;self.common=c;self.policy=();self.work=WORK;self.extra_meta=(c.bounds,c.grams);self.active_work=0;self.dreserve=DEMAND;self.row_max=TOTAL-p.budget-META-DEMAND-(128<<10);self.rows.budget=self.row_max;self.balance();self.deep_audit();self.opened=False
