"""Cheap metadata-only pre-outcome selector and fixed pooled geometry cache.
No Layout/Walsh signs until selected numeric path; actual source/page pins and
full per-selected source proof unchanged. Explicit modeled transient work cap.
"""
from collections import Counter,defaultdict
from dataclasses import dataclass
from time import perf_counter_ns
import zlib
import numpy as np
from ..hkb.contract import require,encode,MAX_READ_BYTES
from ..purple_shared_basis_jan01.codec import shape,layout_key
from ..purple_shared_basis_jan01.gate import Issued
from ..purple_integer_residual_jan01.decoder import IntegerCache
from ..purple_persistent_shared_jan01.gate import PersistentSharedGate
from ..purple_persistent_shared_jan01.certificate import validate_issue,proof
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_selective_integer_jan01.read import selected_decode
from ..purple_adaptive_lu_jan01.lu import RowCache,row_bytes
from ..purple_adaptive_lu_jan01.read import Policy,bin_id
from .pool import Pool,CheapDemand,TOTAL,WORK
@dataclass(frozen=True,slots=True)
class Meta:
    signature:str
    width:int
    r:int
    q:int
    slots:int
    layout_bytes:int
    coords:tuple

def cheap_meta(page,policy,keys):
    # Metadata only, exact layout signature identical to current Layout.
    # No raw numeric payload, no Walsh sign generation or factor operation.
    ids,levels,bits=page.metadata(policy);want=set(keys);j=k=0;coords=[]
    for s in page.slots:
        for _ in s.indices():
            if bits[j]:
                if s.key in want:coords.extend((2*k,2*k+1))
                k+=1
            j+=1
    require(j==len(ids)and k==sum(bits),'exact current residual metadata')
    if not k:return Meta('',0,0,0,0,0,())
    ss=shape(page.slots,bits);sig=layout_key(ss,page.width,policy.seed);layout_bytes=len(ss)*page.width//8+6*k+len(encode([page.width,policy.seed,tuple(s.key for s in ss),k,sig]))+64
    return Meta(sig,page.width,2*k,3*k,len(ss),layout_bytes,tuple(coords))

def work_geometry(meta,path):
    r,q,w,s=meta.r,meta.q,meta.width,meta.slots;k=len(meta.coords)
    if r==0 or path=='row'and k==0:return 4096
    if path=='full':return 8*(5*q*q+8*r*r+12*s*w)+4096
    return 8*(8*r*r+8*r*k+8*r*w+12*s*w)+4096

def full_estimate(meta):return 0 if meta.r==0 else meta.layout_bytes+4*meta.r*(meta.r+1)+80

def nongeometry_bound(keys,groups,inv_heap,meta=None):
    # Exact measured request/descriptor metadata plus conservative returned
    # field and one-at-a-time source evidence scratch envelopes. Actual
    # Python allocator/LAPACK/RSS measured separately; not a hard physical
    # process cap. No unbounded temporary source/numeric cache retained.
    result_bound=len(keys)*64*512+len(keys)*256
    return heap((keys,groups,meta))+inv_heap+result_bound+MAX_READ_BYTES+65536

class PooledReader:
    def __init__(self,gate,policy):
        require(type(gate)is PersistentSharedGate and type(gate.cache)is IntegerCache and gate.cache.budget==TOTAL and gate.policy.carrier=='geo'and gate.policy.lattice_bits==40 and type(policy)is Policy,'explicit fixed pooled lattice/cache policy');self.gate=gate;self.policy=policy;self.rows=RowCache(0);self.demand=CheapDemand();self.pool=Pool(gate.cache,self.rows,self.demand,policy.rows);self.stats=Counter();self.pool.extra_meta=self.stats;self.batch=0
    def cold(self):self.pool.cold();self.batch=0
    def before_source(self):self.pool.finish_call();self.pool.audit('full');self.stats['source_workspace_bound']=self.gate.cache.work+TOTAL
    def after_source(self):self.pool.finish_call();self.pool.audit('full')
    def choose(self,meta,page,keys,force=None):
        co=meta.coords;r=meta.r;k=len(co)
        if force is not None:return force,'forced_'+force
        if not co:return 'row','anchor_only'
        if meta.slots==1:return ('row','singleton_partial')if len(keys)<len(page.slots)else('full','singleton_full')
        if 2*k>r:return 'full','dense'
        if row_bytes(r)*k>self.pool.row_max:return 'full','row_fit_refused'
        b=bin_id(r,k);hot,threshold=self.policy.rule(r,k);self.stats['bin_'+b]+=1
        if not hot and threshold is None:return 'full','uncalibrated'
        streak=self.demand.touch(meta,co,self.batch);hits=self.rows.hits(meta,co)
        if hits==k and hot:return 'row','cached_selected'
        if threshold is not None and streak>=threshold:return 'row','predicted_amortized'
        return 'full','unamortized'
    def read_batch(self,x,keys,force=None):
        require(type(keys)is tuple and 1<=len(keys)<=256 and force in (None,'row','full'),'bounded direct query')
        if type(x)is not Issued or x.gate is not self.gate or not x.current():return tuple(('stale_or_pending',None)for _ in keys)
        t=perf_counter_ns()
        try:inv=validate_issue(x,already_current=True);inv_heap=heap(inv);del inv;self.pool.audit('full')
        except (ValueError,TypeError,AttributeError,KeyError):self.stats['auth_refused']+=1;return tuple(('interference',None)for _ in keys)
        self.stats['auth_ns']+=perf_counter_ns()-t;self.batch+=1;self.stats['batches']+=1;m=x.memory;groups=defaultdict(list);out=[('missing',None)for _ in keys]
        for i,k in enumerate(keys):
            if k in m._index:groups[m._index[k]].append((i,k))
        base_non=nongeometry_bound(keys,groups,inv_heap)
        try:self.pool.charge_work(0,base_non)
        except ValueError:
            self.pool.finish_call();self.stats['workspace_or_full_refused']+=1;return tuple(('interference',None)for _ in keys)
        for pid,uses in groups.items():
            p=m.pages[pid];unique=tuple(dict.fromkeys(k for _,k in uses));self.stats['groups']+=1
            if not (id(p)in self.gate._page_pins and self.gate._page_pins[id(p)][0]is p and self.gate._page_pins[id(p)][1]==p.seal):
                self.stats['auth_refused']+=1
                for i,k in uses:out[i]=('interference',None)
                continue
            t=perf_counter_ns();f=None;path=None;meta=None;before=self.pool.fingerprint()
            try:
                meta=cheap_meta(p,m.policy,unique);self.stats['cheap_shape']+=1;path,why=self.choose(meta,p,unique,force);self.stats['path_'+path]+=1;self.stats['why_'+why]+=1;non=base_non+heap(meta)
                self.pool.charge_work(work_geometry(meta,path),non)
                if path=='row':
                    if meta.coords and meta.slots>1:self.pool.reserve_row(meta.r,len(meta.coords),len(meta.coords)-self.rows.hits(meta,meta.coords))
                    f=selected_decode(p,m.policy,m.templates,unique,self.rows,self.gate.cache.pairs)
                else:
                    self.pool.reserve_full(full_estimate(meta),meta.signature);f=p.decode(m.policy,m.templates,self.gate.cache)
                self.pool.balance();self.pool.audit_if_changed(before,path)
            except (ValueError,TypeError,AttributeError,KeyError,np.linalg.LinAlgError,OverflowError,zlib.error):
                self.stats['row_shape_or_work_refused']+=1;f=None
                # Explicit same numeric full page fallback only if full path
                # itself fits the known combined transient workspace.
                if path=='row'and meta is not None:
                    try:
                        self.pool.charge_work(work_geometry(meta,'full'),base_non+heap(meta));self.pool.reserve_full(full_estimate(meta),meta.signature);f=p.decode(m.policy,m.templates,self.gate.cache);self.stats['full_fallback']+=1;self.pool.audit('full')
                    except (ValueError,TypeError,AttributeError,KeyError,np.linalg.LinAlgError,OverflowError,zlib.error):self.stats['workspace_or_full_refused']+=1;f=None
            finally:self.pool.finish_call()
            self.stats['decode_ns']+=perf_counter_ns()-t
            if f is None:
                for i,k in uses:out[i]=('interference',None)
                continue
            slots={s.key:s for s in p.slots};checked={}
            for i,k in uses:
                if k not in checked:
                    t=perf_counter_ns();self.stats['source_proof_reads']+=1
                    try:proof(x,slots[k],f[k]);checked[k]=('recovered',f[k])
                    except (ValueError,TypeError,AttributeError,KeyError):checked[k]=('interference',None);self.stats['source_refused']+=1
                    self.stats['proof_ns']+=perf_counter_ns()-t
                out[i]=checked[k]
        self.pool.finish_call();oh=heap(out);require(oh<=len(keys)*64*512+len(keys)*256,'returned field workspace envelope');self.stats['returned_metadata_heap_peak']=max(self.stats['returned_metadata_heap_peak'],oh);self.pool.audit('full');return tuple(out)if x.current()else tuple(('stale_or_pending',None)for _ in keys)
    def accounting(self):return dict(self.stats,pool=self.pool.accounting())

class ExactBudgetFullReader:
    """Strong full numeric control with same actual auxiliary resident cap.
    Existing full read path unchanged; only detached geometry allocation audited.
    """
    def __init__(self,gate):self.gate=gate;self.pool=Pool(gate.cache);self.stats=Counter();self.pool.extra_meta=self.stats
    def cold(self):self.pool.cold()
    def before_source(self):self.pool.finish_call();self.pool.audit()
    def after_source(self):self.pool.finish_call();self.pool.audit()
    def read_batch(self,x,keys):
        self.pool.audit();groups=defaultdict(list)
        if x.current():
            for i,k in enumerate(keys):
                if k in x.memory._index:groups[x.memory._index[k]].append((i,k))
            base_non=nongeometry_bound(keys,groups,0);worst=0
            for pid,uses in groups.items():
                p=x.memory.pages[pid];meta=cheap_meta(p,x.memory.policy,tuple(dict.fromkeys(k for _,k in uses)));worst=max(worst,work_geometry(meta,'full'));base_non=max(base_non,nongeometry_bound(keys,groups,0,meta))
            try:self.pool.charge_work(worst,base_non)
            except ValueError:self.pool.finish_call();self.stats['workspace_refused']+=1;return tuple(('interference',None)for _ in keys)
        try:out=x.read_batch(keys);self.pool.audit();return out
        finally:self.pool.finish_call()
    def accounting(self):return dict(self.stats,pool=self.pool.accounting())
