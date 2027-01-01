"""Pre-outcome structural/demand policy over authenticated exact direct reads.
No prediction/outcome information enters selection. Dense/uncached/unamortized
paths use the actual full numeric page, never source substitution.
"""
from collections import Counter,OrderedDict,defaultdict
from time import perf_counter_ns
from dataclasses import dataclass
import zlib
import numpy as np
from ..hkb.contract import require,encode
from ..purple_shared_basis_jan01.codec import shape
from ..purple_shared_basis_jan01.gate import Issued
from ..purple_integer_residual_jan01.decoder import Layout,IntegerCache
from ..purple_persistent_shared_jan01.gate import PersistentSharedGate
from ..purple_persistent_shared_jan01.certificate import validate_issue,proof
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_selective_integer_jan01.read import selected_decode
from .lu import RowCache,row_bytes,H
DEMAND_BUDGET=8192;DEMAND_CAP=48

def geometry_shape(page,policy,keys):
    ids,levels,bits=page.metadata(policy);want=set(keys);j=k=0;coords=[]
    for s in page.slots:
        for _ in s.indices():
            if bits[j]:
                if s.key in want:coords.extend((2*k,2*k+1))
                k+=1
            j+=1
    require(j==len(ids)and k==sum(bits),'exact residual selection metadata');return (Layout.from_slots(shape(page.slots,bits),page.width,policy.seed)if coords else None),tuple(coords)
def bin_id(r,k):
    require(type(r)is int and type(k)is int and 0<k<=r<=256,'bounded selection shape');return ('r32'if r<=32 else'r96'if r<=96 else'r160'if r<=160 else'r256')+':'+('q25'if 4*k<=r else'q50'if 2*k<=r else'dense')
@dataclass(frozen=True,slots=True)
class Policy:
    rows:tuple
    def __post_init__(self):
        require(type(self.rows)is tuple and all(type(x)is tuple and len(x)==3 and type(x[0])is str and type(x[1])is bool and (x[2]is None or type(x[2])is int and 1<=x[2]<=128)for x in self.rows)and len({x[0]for x in self.rows})==len(self.rows),'fixed calibrated pre-outcome policy')
    def rule(self,r,k):
        b=bin_id(r,k);return next(((hot,n)for key,hot,n in self.rows if key==b),(False,None))
class Demand:
    def __init__(self):self.rows=OrderedDict();self.stats=Counter()
    def touch(self,l,coords,batch):
        k=H([l.signature,coords]);old=self.rows.pop(k,None);n=old[0]+1 if old is not None and batch-old[1]<=2 else 1;self.rows[k]=(n,batch)
        while self.rows and (len(self.rows)>DEMAND_CAP or heap(self.rows)>DEMAND_BUDGET):self.rows.popitem(last=False);self.stats['evict']+=1
        self.stats['max_streak']=max(self.stats['max_streak'],n);return n
    def size(self):return heap(self.rows)
class AdaptiveReader:
    def __init__(self,gate,policy,selective_budget=224<<10,total_budget=448<<10):
        require(type(gate)is PersistentSharedGate and type(gate.cache)is IntegerCache and gate.policy.carrier=='geo'and gate.policy.lattice_bits==40 and type(policy)is Policy and type(selective_budget)is int and DEMAND_BUDGET<=selective_budget and gate.cache.budget+selective_budget<=total_budget,'explicit adaptive exact lattice/cache policy');self.gate=gate;self.policy=policy;self.selective_budget=selective_budget;self.total_budget=total_budget;self.cache=RowCache(selective_budget-DEMAND_BUDGET);self.demand=Demand();self.stats=Counter();self.batch=0
    def cold(self):self.cache.clear();self.demand=Demand();self.batch=0
    def choose(self,p,policy,keys,force=None):
        l,coords=geometry_shape(p,policy,keys)
        if force is not None:return force,'forced_'+force,l,coords
        if not coords:return 'row','anchor_only',l,coords
        if len(l.keys)==1:return ('row','singleton_partial',l,coords)if len(keys)<len(p.slots)else('full','singleton_full',l,coords)
        streak=self.demand.touch(l,coords,self.batch);r=len(coords);b=bin_id(l.r,r);hot,threshold=self.policy.rule(l.r,r);self.stats['bin_'+b]+=1
        if 2*r>l.r:return 'full','dense',l,coords
        if row_bytes(l.r)*r>self.cache.budget:return 'full','row_fit_refused',l,coords
        hits=self.cache.hits(l,coords)
        if hits==r and hot:return 'row','cached_selected',l,coords
        if threshold is not None and streak>=threshold:return 'row','predicted_amortized',l,coords
        return 'full','unamortized_or_uncalibrated',l,coords
    def read_batch(self,x,keys,force=None):
        require(type(keys)is tuple and 1<=len(keys)<=256 and force in (None,'row','full'),'bounded direct query')
        if type(x)is not Issued or x.gate is not self.gate or not x.current():return tuple(('stale_or_pending',None)for _ in keys)
        t=perf_counter_ns()
        try:validate_issue(x,already_current=True)
        except (ValueError,TypeError,AttributeError,KeyError):self.stats['auth_refused']+=1;return tuple(('interference',None)for _ in keys)
        self.stats['auth_ns']+=perf_counter_ns()-t;self.batch+=1;self.stats['batches']+=1;m=x.memory;groups=defaultdict(list);out=[('missing',None)for _ in keys]
        for i,k in enumerate(keys):
            if k in m._index:groups[m._index[k]].append((i,k))
        for pid,uses in groups.items():
            p=m.pages[pid];unique=tuple(dict.fromkeys(k for _,k in uses));self.stats['groups']+=1
            if not (id(p)in self.gate._page_pins and self.gate._page_pins[id(p)][0]is p and self.gate._page_pins[id(p)][1]==p.seal):
                self.stats['auth_refused']+=1
                for i,k in uses:out[i]=('interference',None)
                continue
            t=perf_counter_ns();f=None
            try:
                path,why,l,coords=self.choose(p,m.policy,unique,force);self.stats['path_'+path]+=1;self.stats['why_'+why]+=1
                if path=='row':f=selected_decode(p,m.policy,m.templates,unique,self.cache,self.gate.cache.pairs)
                else:f=p.decode(m.policy,m.templates,self.gate.cache)
            except (ValueError,TypeError,AttributeError,KeyError,np.linalg.LinAlgError,OverflowError,zlib.error):
                self.stats['row_or_shape_refused']+=1;self.stats['full_fallback']+=1;f=p.decode(m.policy,m.templates,self.gate.cache)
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
        return tuple(out)if x.current()else tuple(('stale_or_pending',None)for _ in keys)
    def accounting(self):return dict(self.stats,total_budget=self.total_budget,common=self.gate.cache.accounting(),row_cache=self.cache.accounting(),demand=dict(self.demand.stats,entries=len(self.demand.rows),bytes=self.demand.size(),budget=DEMAND_BUDGET),policy=self.policy.rows)
