"""Exact source canonical-only adapter on unchanged W41 full source path."""
from time import perf_counter_ns
from ..hkb.contract import require
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_persistent_shared_jan01.certificate import check_fields
from ..purple_vector_lattice_jan01.decode import checked
from ..purple_vector_lattice_jan01.read import Geo,Flat
from .proof import proof,WORK as EXTRA
class Mixin:
    def data(self,x,keys,inv,groups):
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
                    try:
                        base=self.pool.active_work if hasattr(self,'pool')else self.stats.get('known_work_peak',0)
                        cap=self.pool.work if hasattr(self,'pool')else self.gate.cache.work;require(base+EXTRA<=cap,'bounded canonical proof workspace');self.stats['proof_extra_work_peak']=max(self.stats['proof_extra_work_peak'],EXTRA);self.stats['proof_combined_work_peak']=max(self.stats['proof_combined_work_peak'],base+EXTRA)
                        proof(x,slots[k],f[k],self.stats,self.proof_mode);checked_fields[k]=('recovered',f[k])
                    except (ValueError,TypeError,AttributeError,KeyError):checked_fields[k]=('interference',None)
                    self.stats['source_proof_ns']+=perf_counter_ns()-t;self.stats['source_proofs']+=1
                out[i]=checked_fields[k]
        require(heap(out)<=len(keys)*64*512+len(keys)*256,'bounded returned field metadata');return tuple(out)if x.current()else tuple(('stale_or_pending',None)for _ in keys)
class GeoProof(Mixin,Geo):
    def __init__(self,gate,p,proof_mode='vector'):
        require(proof_mode in('vector','ordinary'),'explicit guarded source canonical proof');super().__init__(gate,p,'vector');self.proof_mode=proof_mode
class FlatProof(Mixin,Flat):
    def __init__(self,gate,proof_mode='vector'):
        require(proof_mode in('vector','ordinary'),'explicit guarded source canonical proof');super().__init__(gate,'vector');self.proof_mode=proof_mode
