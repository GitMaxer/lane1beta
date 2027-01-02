"""Actual typed HKB heterogeneous source pool vs separate direct calls."""
import json
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody,Frame
from .benchmark_observed_compact_mixed_atlas import world
from .current_phase_image import PhaseBasis
from .current_phase_ranking import observed_phase_ranking
from .observed_compact_mixed_atlas import observed_compact_mixed_intersection
from .current_geometry_batch import CompactMixedPlan,PhaseRankPlan,execute_current_geometry_batch

def run():
    rows=[];read0=KnowledgeBody.read;wire0=Frame.wire
    counts=[0,0]
    def read(owner,p,*a,**kw):counts[0]+=1;return read0(owner,p,*a,**kw)
    def wire(frame):counts[1]+=1;return wire0(frame)
    KnowledgeBody.read=read;Frame.wire=wire
    try:
        for seed in (26201,26207,26211):
            rng=np.random.default_rng(seed)
            for d in (9,24,64):
                b,s,c,g,e,truth=world(seed,d,12,'measured');ns=b._owner.namespace;raw=b.dumps()
                for count in (2,4,8):
                    # Different numerical requests, same explicit source inventory.
                    plans=[]
                    for i in range(count):
                        if i%2==0:plans.append(CompactMixedPlan(s,g,c,(3+i//2,)*d,exclusions=e))
                        else:
                            basis=PhaseBasis(rng.normal(size=(32,2*d))*.25/np.sqrt(d),np.zeros(32))
                            plans.append(PhaseRankPlan(s,g.comparisons[0].near,c,basis,(3+i//2,)*d,k=3))
                    plans=tuple(plans)
                    def separate():
                        owner=KnowledgeBody.loads(raw);counts[:]=[0,0];t=perf_counter()
                        out=[]
                        for p in plans:
                            if type(p)is CompactMixedPlan:
                                r=observed_compact_mixed_intersection(owner,namespace=ns,spec=p.spec,positive=p.positive,exclusions=p.exclusions,candidates=p.candidates,precision=p.precision,engine=p.engine)
                            else:r=observed_phase_ranking(owner,namespace=ns,spec=p.spec,query=p.query,candidates=p.candidates,basis=p.basis,depths=p.depths,k=p.k)
                            out.append(r)
                        return tuple(out),tuple(counts),(perf_counter()-t)*1000,owner.dumps()
                    def pooled():
                        owner=KnowledgeBody.loads(raw);counts[:]=[0,0];t=perf_counter();r=execute_current_geometry_batch(owner,namespace=ns,plans=plans);ms=(perf_counter()-t)*1000
                        return r,tuple(counts),ms,owner.dumps()
                    if seed%2 and count==4:batch,bc,bt,br=pooled();sep,sc,st,sr=separate()
                    else:sep,sc,st,sr=separate();batch,bc,bt,br=pooled()
                    assert batch.results==sep and bc[0]==batch.actual_calls and sc[0]==batch.logical_calls and br==sr==raw
                    rows.append(dict(seed=seed,facets=d,plans=count,logical_calls=sc[0],actual_calls=bc[0],logical_frame_serializations=sc[1],actual_frame_serializations=bc[1],logical_bytes=batch.logical_source_bytes,actual_bytes=batch.actual_source_bytes,separate_ms=st,batch_ms=bt))
    finally:KnowledgeBody.read=read0;Frame.wire=wire0
    return dict(rows=rows,caveat='Actual typed HKB read/current Frame serialization instrumentation; fresh owner clone per arm, heterogeneous compact mixed+phase ranking, exact same result. Call-local owner serialized, no persistent source authority, no native or graph result.')
if __name__=='__main__':print(json.dumps(run(),indent=2))
