"""One fixed total geometry cache split between exact factor and modular basis.
Actual source authority unchanged; each successful read uses source proof and
authenticated exact spectrum, not cache contents as fact authority.
"""
from collections import Counter,defaultdict
from threading import get_ident
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import require
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_pooled_geometry_jan01.read import cheap_meta,work_geometry,nongeometry_bound
from ..purple_stream_walsh_jan01.read import Pool as OriginalPool,Static,TOTAL,WORK
from ..purple_pooled_geometry_jan01.pool import CheapDemand,META,DEMAND
from ..purple_adaptive_lu_jan01.lu import RowCache
from ..purple_geometry_ledger_jan01.ledger import GuardedPair
from ..purple_integer_residual_jan01.decoder import IntegerCache
from .gate import TransportGate,TransportIssued,inventory
from ..purple_cached_adic_transport_jan01.read import Reader as PriorReader,Pool
from ..hkb.joint import factual
from ..hkb.superposition import Slot,_probe
from ..purple_hkb_delta_issuance_jan01.directory import descriptor,lookup
from ..purple_shared_basis_jan01.gate import match
from ..purple_cached_adic_transport_jan01 import basis
from ..purple_native_adic_source_jan01 import direct
from . import planner
from ..purple_native_adic_compile_jan01 import kernel,compiler

def native_read_batch(x,keys):
    require(type(x)is TransportIssued and type(keys)is tuple and 1<=len(keys)<=256,'exact existing current V3 transport capability')
    if not x.current():return tuple(('stale_or_pending',None)for _ in keys)
    m=x.memory;g=x.gate;require(g.read_mode=='cached'and type(g.basis)is basis.Cache and g.basis.opened,'explicit controlled native candidate only')
    try:inv=inventory(m,x.root,x.count,g._page_pins)
    except (ValueError,TypeError,AttributeError):return tuple(('interference',None)for _ in keys)
    groups=defaultdict(list);out=[('missing',None)for _ in keys]
    for i,k in enumerate(keys):
        if k in m._index:groups[m._index[k]].append((i,k))
    for pid,uses in groups.items():
        p=m.pages[pid];require(g._page_pins[id(p)][0]is p and g._page_pins[id(p)][1]==p.auth_pin,'current authenticated spectrum pin')
        if p.kind=='adic8':
            try:f=direct.decode(p,m.policy,m.templates,g.cache,g.stats,g.read_mode,g.basis)
            except (ValueError,TypeError,AttributeError,OverflowError,IndexError,OSError,np.linalg.LinAlgError)as exc:g.stats['direct_fallback']+=1;f=p.decode(m.policy,m.templates,g.cache,g.stats,'python')
        else:f=p.decode_read(m.policy,m.templates,g.cache,g.stats,g.read_mode,g.basis,g.restore_mode)
        if type(f)is not dict or set(f)!={s.key for s in p.slots}or any(f[s.key].mask!=s.mask or descriptor(s)!=inv.get(s.key)for s in p.slots):
            for i,k in uses:out[i]=('interference',None)
            continue
        slots={s.key:s for s in p.slots};checked={}
        for i,k in uses:
            if k not in checked:
                fact=factual(m.owner,_probe(k));ok=fact.evidence.status=='observed'and fact.paired.rows and Slot.from_facts(k,fact)==slots[k]and descriptor(slots[k])==lookup(x.root,k)and match(f[k],fact.paired,m.policy);checked[k]=('recovered',f[k])if ok else('interference',None);g.stats['source_proofs']+=1
            out[i]=checked[k]
    return tuple(out)if x.current()else tuple(('stale_or_pending',None)for _ in keys)
class Reader(PriorReader):
    def __init__(self,gate,p=32):
        require(type(gate)is TransportGate and gate.read_mode=='cached'and gate.basis is not None,'explicit detached candidate, same frozen cache/source authority')
        self.gate=gate;self.mod=gate.basis;self.reserve=gate._basis_cap;self.meta=gate.meta;self.pool=Pool(gate,p,TOTAL-self.reserve-planner.RESERVE);self.stats=Counter();self.pool.extra_meta=self.stats
    def check_cache(self):
        if self.gate.cache is not self.pool.common or self.gate.basis is not self.mod or self.gate.meta is not self.meta or self.gate._basis_cap!=self.reserve or self.pool.total+self.reserve+planner.RESERVE!=TOTAL:self.pool.retire('replaced mixed cache');raise ValueError('replaced/expanded mixed cache')
    def read_batch(self,x,keys):
        require(type(keys)is tuple and 1<=len(keys)<=256,'bounded direct modular transport read')
        if type(x)is not TransportIssued or x.gate is not self.gate or not x.current():return tuple(('stale_or_pending',None)for _ in keys)
        try:
            self.check_cache();self.pool.begin()
            if self.mod:self.mod.begin()
        except ValueError:
            self.pool.opened=False
            if self.mod:self.mod.opened=False
            return tuple(('interference',None)for _ in keys)
        try:
            t=perf_counter_ns();inv=inventory(x.memory,x.root,x.count,self.gate._page_pins);iv=heap(inv);del inv;groups=defaultdict(list)
            for i,k in enumerate(keys):
                if k in x.memory._index:groups[x.memory._index[k]].append(k)
            self.stats['auth_ns']+=perf_counter_ns()-t;non=nongeometry_bound(keys,groups,iv);worst=0
            for pid,ks in groups.items():
                p=x.pages[pid];m=cheap_meta(p,x.memory.policy,tuple(dict.fromkeys(ks)));geo=work_geometry(m,'full');rr=min(m.width,m.r+16);geo+=8*(8*rr*rr+8*rr*16)+65536;extra=65536+max(1,p.width,2*sum(s.mask.bit_count()for s in p.slots))*1024+4*(p.original_bytes+len(p.packet))
                if p.kind=='adic8':extra+=compiler.work_bound(p.envelope().layout(x.memory.policy),8)+kernel.WORK
                worst=max(worst,geo+extra)
            self.pool.charge_work(worst,non);self.meta.touch(x.memory,keys);t=perf_counter_ns();out=native_read_batch(x,keys);self.stats['read_ns']+=perf_counter_ns()-t;self.stats['batches']+=1
            if self.mod:self.mod.end()
            self.pool.end();return out
        except (ValueError,TypeError,AttributeError,KeyError):
            self.stats['refused']+=1;return tuple(('interference',None)for _ in keys)
        finally:
            self.pool.opened=False;self.pool.finish_call()
            if self.mod:self.mod.opened=False
    def accounting(self):
        a=self.pool.accounting();b=self.mod.accounting()if self.mod else {};pm=self.meta.accounting();actual=a['actual_aux_heap']+b.get('actual_aux_heap',0)+pm['actual'];charged=a['charged']+b.get('charged',0)+pm['charged'];require(actual<=charged<=TOTAL,'same total factored+modular auxiliary cap')
        return dict(self.stats,pool=a,modular=b,combined_aux_actual=actual,combined_aux_charged=charged,total=TOTAL,native=kernel.status(),planner=pm)
