"""Detached numeric-only adapter with unchanged full source authority.
Same custom read path for ordinary and vector controls. No monkeypatch.
"""
from collections import Counter,defaultdict
from time import perf_counter_ns
from ..hkb.contract import require
from ..purple_shared_basis_jan01.gate import Issued
from ..purple_persistent_shared_jan01.gate import PersistentSharedGate
from ..purple_persistent_shared_jan01.certificate import validate_issue,check_fields,proof
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_pooled_geometry_jan01.read import cheap_meta,work_geometry,nongeometry_bound
from ..purple_stream_walsh_jan01.read import StaticReader
from ..purple_packed_factor_jan01.read import Reader as PackedReader
from ..purple_pooled_geometry_jan01.pool import WORK,TOTAL
from .decode import checked,work_bound

class Adapter:
    def data(self,x,keys,inv,groups):
        # Original Issued.read_batch does its second full current check
        # before per-page decode, and full check at final output. Keep both.
        if not x.current():return tuple(('stale_or_pending',None)for _ in keys)
        m=x.memory;out=[('missing',None)for _ in keys]
        for pid,uses in groups.items():
            p=m.pages[pid];f=checked(p,m.policy,m.templates,self.gate.cache,self.stats,self.mode)
            if f is not None:
                try:check_fields(x,p,f,inv)
                except (ValueError,TypeError,AttributeError,KeyError):f=None
            if f is None:
                for i,k in uses:out[i]=('interference',None)
                continue
            slots={s.key:s for s in p.slots};checked_fields={}
            for i,k in uses:
                if k not in checked_fields:
                    t=perf_counter_ns()
                    try:proof(x,slots[k],f[k]);checked_fields[k]=('recovered',f[k])
                    except (ValueError,TypeError,AttributeError,KeyError):checked_fields[k]=('interference',None)
                    self.stats['source_proof_ns']+=perf_counter_ns()-t;self.stats['source_proofs']+=1
                out[i]=checked_fields[k]
        require(heap(out)<=len(keys)*64*512+len(keys)*256,'bounded returned field metadata');return tuple(out)if x.current()else tuple(('stale_or_pending',None)for _ in keys)
    def groups(self,x,keys):
        g=defaultdict(list)
        for i,k in enumerate(keys):
            if k in x.memory._index:g[x.memory._index[k]].append((i,k))
        return g
class Geo(Adapter,StaticReader):
    def __init__(self,gate,p,mode='vector'):
        require(mode in('ordinary','vector'),'fixed detached numeric mode');super().__init__(gate,p);self.mode=mode
    def read_batch(self,x,keys):
        require(type(keys)is tuple and 1<=len(keys)<=256,'bounded direct query')
        if type(x)is not Issued or x.gate is not self.gate or not x.current():return tuple(('stale_or_pending',None)for _ in keys)
        try:self.check_cache();self.pool.begin()
        except ValueError:return tuple(('interference',None)for _ in keys)
        try:
            t=perf_counter_ns();inv=validate_issue(x,already_current=True);iv=heap(inv);groups=self.groups(x,keys);self.stats['auth_ns']+=perf_counter_ns()-t;non=nongeometry_bound(keys,groups,iv);worst=0
            for pid,uses in groups.items():
                p=x.pages[pid];m=cheap_meta(p,x.memory.policy,tuple(dict.fromkeys(k for _,k in uses)));geo=work_geometry(m,'full');rr=min(m.width,m.r+16);geo+=8*(8*rr*rr+8*rr*16)+65536;extra=work_bound(p,x.memory.policy)if self.mode=='vector'else 0;worst=max(worst,geo+extra)
            self.pool.charge_work(worst,non);t=perf_counter_ns();out=self.data(x,keys,inv,groups);self.stats['read_ns']+=perf_counter_ns()-t;self.stats['batches']+=1;self.pool.end();return out
        except (ValueError,TypeError,AttributeError,KeyError):self.stats['refused']+=1;return tuple(('interference',None)for _ in keys)
        finally:self.pool.opened=False;self.pool.finish_call()
class Flat(Adapter):
    def __init__(self,gate,mode='vector'):
        require(type(gate)is PersistentSharedGate and gate.policy.carrier=='flat'and gate.policy.lattice_bits==40 and mode in('ordinary','vector'),'fixed actual shared packed flat');self.gate=gate;self.mode=mode;self.stats=Counter()
    def read_batch(self,x,keys):
        require(type(keys)is tuple and 1<=len(keys)<=256,'bounded direct query')
        if type(x)is not Issued or x.gate is not self.gate or not x.current():return tuple(('stale_or_pending',None)for _ in keys)
        try:
            t=perf_counter_ns();inv=validate_issue(x,already_current=True);groups=self.groups(x,keys);self.stats['auth_ns']+=perf_counter_ns()-t;known=nongeometry_bound(keys,groups,heap(inv))+max((work_bound(x.pages[i],x.memory.policy)for i in groups),default=0);require(known<=WORK,'same known vector workspace');self.stats['known_work_peak']=max(self.stats['known_work_peak'],known);return self.data(x,keys,inv,groups)
        except (ValueError,TypeError,AttributeError,KeyError):self.stats['refused']+=1;return tuple(('interference',None)for _ in keys)
    def accounting(self):return dict(self.stats)
