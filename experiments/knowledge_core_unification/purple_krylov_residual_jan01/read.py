"""Detached current issued-M exact matrix-free read.
Rank/condition already qualified by the current persistent shared gate's
complete issuance. Every returned field receives independent source proof.
Never used to qualify new candidate pages or substitute source numeric values.
"""
from collections import Counter,defaultdict,OrderedDict
from dataclasses import dataclass
from time import perf_counter_ns
import zlib
import numpy as np
from ..hkb.contract import require
from ..purple_shared_basis_jan01.codec import shape
from ..purple_shared_basis_jan01.gate import Issued
from ..purple_persistent_shared_jan01.gate import PersistentSharedGate
from ..purple_persistent_shared_jan01.certificate import validate_issue,proof
from ..purple_integer_residual_jan01.decoder import IntegerCache,Q
from ..purple_selective_integer_jan01.read import selected_decode
from ..purple_pooled_geometry_jan01.read import cheap_meta,full_estimate,work_geometry,nongeometry_bound
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .solver import integer_candidate,MAX_ITER,WORK
from ..purple_geometry_ledger_jan01.ledger import LedgerPool
from ..purple_adaptive_lu_jan01.lu import RowCache
from ..purple_pooled_geometry_jan01.pool import CheapDemand
TOTAL=448<<10;SELECTOR=8192
@dataclass(frozen=True)
class Policy:
    bins:tuple
    def __post_init__(self):require(type(self.bins)is tuple and all(type(x)is tuple and len(x)==3 and x[0]in(256,512)and type(x[1])is int and 32<=x[1]<=512 and x[1]%32==0 and type(x[2])is bool for x in self.bins),'frozen dev rank policy')
    def choose(self,w,r):return next((b for a,n,b in self.bins if a==w and rank_bin(r)==n),False)
def rank_bin(r):return min(512,max(32,((r+31)//32)*32))
@dataclass(frozen=True)
class RankPin:
    page:object
    seal:str
    epoch:int
    generation:str
    source:str
    layout:str
    def current(self,x,l):
        g=x.gate;p=self.page
        return type(x)is Issued and g.issued is x and g.pending is None and g.guard.current()and self.epoch==x.epoch==g.guard.epoch and self.generation==x.generation and self.source==x.source_seal and l.signature==self.layout and id(p)in g._page_pins and g._page_pins[id(p)][0]is p and g._page_pins[id(p)][1]==p.seal==self.seal
class Solve:
    def __init__(self,reader,x,page,meta,mode,limit):self.reader=reader;self.x=x;self.page=page;self.meta=meta;self.mode=mode;self.limit=limit;self.stats=reader.stats;self.pin=RankPin(page,page.seal,x.epoch,x.generation,x.source_seal,meta.signature)
    def solve(self,l,y,coords,pairs):
        require(self.pin.current(self.x,l),'independent issued rank/condition pin required');self.stats['rank_pin_verified']+=1
        if self.mode=='pcg':
            v=integer_candidate(l,y,self.limit,self.reader.gate.cache.work,self.reader.kstats,self.reader.kernel)
        else:
            _,_,bits=self.page.metadata(self.x.memory.policy);ss=shape(self.page.slots,bits);a,inv,_=self.reader.gate.cache.get(ss,l.width,l.seed);raw=y.astype(float)/(Q*np.sqrt(l.width));v=np.rint((inv@raw)*Q).astype(np.int64);require(np.max(np.abs(v),initial=0)<=Q and np.array_equal(l.forward_int(v),y),'full selected exact integer certificate')
            self.stats['selected_full_exact']+=1
        require(self.pin.current(self.x,l),'stale rank pin after numeric solve');return v[list(coords)]
class Reader:
    def __init__(self,gate,policy,mode='adaptive',limit=MAX_ITER,fallback=True,kernel='numpy'):
        require(type(gate)is PersistentSharedGate and type(gate.cache)is IntegerCache and gate.policy.carrier=='geo'and gate.policy.lattice_bits==40 and type(policy)is Policy and mode in('adaptive','pcg','selected_full')and type(fallback)is bool and kernel in('numpy','native')and type(limit)is int and 1<=limit<=MAX_ITER,'explicit detached issued Krylov policy');require(gate.cache.budget==TOTAL and gate.cache.work==WORK,'matched geometry budget incl selector');self.gate=gate;self.policy=policy;self.mode=mode;self.limit=limit;self.fallback=fallback;self.kernel=kernel;self.stats=Counter();self.kstats=Counter();self.seen=OrderedDict();self.pool=LedgerPool(gate,RowCache(0),CheapDemand(),policy.bins);self.pool.extra_meta=(self.seen,self.stats,self.kstats,self.policy)
    def check_cache(self):
        if self.gate.cache is not self.pool.common:self.pool.retire('replaced cache');raise ValueError('replaced cache')
    def cold(self):self.check_cache();self.seen.clear();self.pool.cold()
    def before_source(self):self.check_cache();self.pool.begin()
    def after_source(self):self.pool.end(source=True)
    def controlled(self,fn):
        self.check_cache();self.pool.begin()
        try:return fn()
        finally:self.pool.end(source=True)
    def choice(self,m):
        if not m.coords:return 'pcg','anchor_only'
        if self.mode!='adaptive':return ('full','forced_full')if self.mode=='selected_full'else('pcg','forced_pcg')
        if m.slots==1:return 'pcg','analytic_singleton'
        if m.signature in self.gate.cache.entries:return 'full','hot_factor'
        if not self.policy.choose(m.width,m.r):return 'full','dev_no_gain'
        old=self.seen.pop(m.signature,0);count=min(old+1,3);self.seen[m.signature]=count
        while len(self.seen)>24:self.seen.popitem(last=False)
        while heap(self.seen)>SELECTOR-1024:self.seen.popitem(last=False)
        if count>=3 and full_estimate(m)<=self.gate.cache.factor_budget:return 'full','amortize_factor'
        return 'pcg','dev_cold_gain'
    def read_batch(self,x,keys):
        if type(x)is not Issued or x.gate is not self.gate or not x.current():return tuple(('stale_or_pending',None)for _ in keys)
        if self.gate.cache is not self.pool.common:self.pool.retire('replaced cache');return tuple(('interference',None)for _ in keys)
        try:self.pool.begin()
        except ValueError:return tuple(('interference',None)for _ in keys)
        try:
            out=self._read(x,keys);self.pool.end();return out
        except ValueError:return tuple(('interference',None)for _ in keys)
        finally:self.pool.opened=False;self.pool.finish_call()
    def _read(self,x,keys):
        require(type(keys)is tuple and 1<=len(keys)<=256,'bounded direct query')
        if type(x)is not Issued or x.gate is not self.gate or not x.current():return tuple(('stale_or_pending',None)for _ in keys)
        t=perf_counter_ns()
        try:inv=validate_issue(x,already_current=True);iv=heap(inv);del inv
        except (ValueError,TypeError,AttributeError,KeyError):self.stats['auth_refused']+=1;return tuple(('interference',None)for _ in keys)
        self.stats['auth_ns']+=perf_counter_ns()-t;self.stats['batches']+=1;m=x.memory;groups=defaultdict(list);out=[('missing',None)for _ in keys]
        for i,k in enumerate(keys):
            if k in m._index:groups[m._index[k]].append((i,k))
        base_non=nongeometry_bound(keys,groups,iv);require(base_non<=WORK,'known query workspace')
        for pid,uses in groups.items():
            p=m.pages[pid];unique=tuple(dict.fromkeys(k for _,k in uses));self.stats['groups']+=1
            if not (id(p)in self.gate._page_pins and self.gate._page_pins[id(p)][0]is p and self.gate._page_pins[id(p)][1]==p.seal):
                self.stats['auth_refused']+=1
                for i,k in uses:out[i]=('interference',None)
                continue
            t=perf_counter_ns();f=None;path=None
            try:
                meta=cheap_meta(p,m.policy,unique);path,why=self.choice(meta);self.stats['path_'+path]+=1;self.stats['why_'+why]+=1
                geo=8*(24*meta.slots*meta.width+24*meta.r+12*meta.q+16*meta.width)+65536 if path=='pcg'else work_geometry(meta,'full');self.stats['known_work_peak']=max(self.stats['known_work_peak'],geo+base_non);require(geo+base_non<=WORK,'combined bounded work');self.pool.charge_work(geo,base_non);f=selected_decode(p,m.policy,m.templates,unique,Solve(self,x,p,meta,path,self.limit),self.gate.cache.pairs)
            except (ValueError,TypeError,AttributeError,KeyError,np.linalg.LinAlgError,OverflowError,zlib.error):
                self.stats['candidate_refused']+=1
                if path=='pcg'and self.fallback:
                    tf=perf_counter_ns();self.stats['fallback_calls']+=1
                    try:
                        geo2=work_geometry(meta,'full');require(geo2+geo+base_non<=WORK,'fallback combined work including candidate exception');self.stats['fallback_work_peak']=max(self.stats['fallback_work_peak'],geo2+geo+base_non);self.pool.charge_work(geo2+geo,base_non);f=selected_decode(p,m.policy,m.templates,unique,Solve(self,x,p,meta,'full',self.limit),self.gate.cache.pairs)
                    except (ValueError,TypeError,AttributeError,KeyError,np.linalg.LinAlgError,OverflowError,zlib.error):self.stats['fallback_refused']+=1
                    self.stats['fallback_ns']+=perf_counter_ns()-tf
            self.stats['decode_ns']+=perf_counter_ns()-t;self.pool.finish_call()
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
    def accounting(self):return dict(self.stats,krylov=dict(self.kstats),selector_heap=heap(self.seen),common=self.gate.cache.accounting(),pool=self.pool.accounting())
