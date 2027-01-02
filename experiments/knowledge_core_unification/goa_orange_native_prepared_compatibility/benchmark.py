"""Logical traffic and exact selection parity, not a latency or organism test."""
import json
from .adapter import PreparedNativeCompatibility,OrientationInput
from .test_compatibility import fixture,baseline,compare,TYPES
from ..goa_orange_reading.reading import LocalPhaseChart
from ..goa_orange_reading.projection_screen import ProjectionScreenSession
from ziwago.memory.native_knowledge_core import ROLES


def main():
    rows=[]
    for seed in (23001,23003,23007):
        port,code,act=fixture(seed);chart=LocalPhaseChart.gaussian(port.bank.layout,2,seed=seed)
        for geometry,ori in [('identity',(None,None,None)),('phase',tuple(OrientationInput(chart,(.01,.02),(r,))for r in ROLES))]:
            base,_=baseline(port,code,act,ori)
            for cls in TYPES:
                x=PreparedNativeCompatibility(port,cls,max_prepared_bytes=131072);receipts=[];stats=[]
                for i,o in enumerate(ori):
                    opts={}if o is None else dict(chart=o.chart,delta=o.delta,phase_roles=o.phase_roles)
                    if cls is ProjectionScreenSession:
                        v=x.reader.prepare_projection(code,act,active=(i,),project_roles=True)
                        r=x.reader.read_projected_C((),v,code,act,**opts)
                    else:
                        v=x.reader.prepare_role(i,code,act,packing='slab',storage='fp32')
                        r=x.reader.read_hybrid_C((v,),code,act,**opts)
                    receipts.append(r.receipt);stats.append(r.stats)
                out=x.select(port,tuple(receipts),code=code,activation=act,orientations=ori);compare(out.selection,base)
                rows.append(dict(seed=seed,geometry=geometry,session=cls.__name__,selection=out.selection.status,
                    prepared_payload_bytes=out.prepared_payload_bytes,direct_payload_bytes=out.direct_payload_bytes,
                    prepared_build_source_bytes=sum(s.build_source_bytes for s in stats),
                    prepared_local_matrix_bytes=sum(s.local_matrix_bytes_read for s in stats),
                    prepared_array_bytes_sum=sum(s.prepared_bytes if cls is ProjectionScreenSession else s.prepared_array_bytes for s in stats),
                    direct_scoring_reads=out.direct_scoring_reads,direct_metadata_pages=out.direct_metadata_pages,
                    prepared_qualification_calls=out.prepared_qualification_calls,direct_qualification_calls=out.direct_qualification_calls,
                    source_fingerprint_bytes=sum(r.counts.source_fingerprint_bytes for r in receipts)))
    print(json.dumps(dict(rows=rows,scope='synthetic Event component fixtures, logical bytes not RSS/network/energy; no ticks'),indent=2))

if __name__=='__main__':main()
