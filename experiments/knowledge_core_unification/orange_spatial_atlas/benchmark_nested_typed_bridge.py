"""A83 existing Atlas envelope/HKB Query contract with actual OEWN C.
Query fields are independently generated API fixtures, NOT native HMCE
readouts. ZAP and post-CA3 inspected as metadata-only consumer references.
"""
import argparse,json,time
from pathlib import Path
from dataclasses import replace
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import Query,LABELS
from .benchmark_typed_neighborhood_atlas import source,groups
from .benchmark_hierarchical_atlas import PIN
from .benchmark_nested_typed_lifecycle import W,refuse
from .nested_typed_owner import NestedTypedOwner
from .nested_typed_bridge import TypedAtlasBridge

def query(view,rng,*,identity=None,provenance=None,uncertain=False):
    # This fixture is independent of every C coordinate, but binds to
    # the explicit source metadata and exact declared entity.
    v=rng.uniform(-1,1,64).tolist()
    o=dict(version='hkb.query.v1',scope=view.scope,context=view.context,time=0,
        provenance=view.source_pin if provenance is None else provenance,cue64=v,micro={LABELS[0]:[.2,.3,.5]},uncertain=uncertain,
        orientations=[dict(predicate='observed_relation',from_role='source',identity=view.identity if identity is None else identity,to_role='target',confidence=.8)])
    return json.dumps(o,sort_keys=True,separators=(',',':')).encode()
def run(seed,ids,edges):
    g=groups(edges);rng=np.random.default_rng(seed);eligible=sorted(h for h,z in g.items()if 3<=len(z)<=24);sample=rng.choice(eligible,64,replace=False)
    owner=NestedTypedOwner();bridge=TypedAtlasBridge(owner,context='typed-geometry');counts=dict(charts=0,exact_envelope=0,numeric_prefix=0,hkb_concordance=0,
        unchanged_hkb_packet=0,typed_ref=0,invalid_hkb_refused=0,invalid_receiver_refused=0,stale_bundle_refused=0,mixed_sidecar_refused=0)
    bytes_=[];cost=[]
    for h in sample:
        allr=g[int(h)];identity=ids[int(h)] if isinstance(ids,list)else str(h)
        a=W(identity,0,allr);t0=time.perf_counter();l=owner.register(a,seed);p=None;v=None
        for width in (64,256,512):
            if width>64:l=owner.extend(l)
            pkt=bridge.issue(l);view=bridge.verify(l,pkt);assert view.values.tobytes()==owner.read(l).payload;counts['exact_envelope']+=1
            if p is not None:
                assert v.values.tobytes()==view.values[:v.width].tobytes();counts['numeric_prefix']+=1
                counts['stale_bundle_refused']+=refuse(lambda:bridge.verify(l,p))
                counts['mixed_sidecar_refused']+=refuse(lambda:bridge.verify(l,replace(pkt,atlas=p.atlas)))
            v=view;p=pkt
            q=query(view,rng);pin=sha256(q).hexdigest();before=Query.parse(q).wire()
            r=bridge.inspect_hkb(l,pkt,q,expected_query_sha=pin);assert r.status=='separate_geometry_only'and not r.execution_permitted;counts['hkb_concordance']+=1
            assert Query.parse(q).wire()==before and pin==sha256(q).hexdigest();counts['unchanged_hkb_packet']+=1
            for consumer in ('zap','post_ca3'):
                ref=bridge.inspect_receiver(l,pkt,consumer=consumer,schema='atlas.role_bundle.v1',source_pin=view.source_pin,chart_pin=view.chart_pin,width=width,adapter_pin='b'*64)
                assert ref.status=='metadata_only'and not ref.authority and not ref.execution_permitted;counts['typed_ref']+=1
            for bad in (query(view,rng,identity='other'),query(view,rng,uncertain=True),query(view,rng,provenance='c'*64)):
                counts['invalid_hkb_refused']+=refuse(lambda:bridge.inspect_hkb(l,pkt,bad,expected_query_sha=sha256(bad).hexdigest()))
            counts['invalid_hkb_refused']+=refuse(lambda:bridge.inspect_hkb(l,pkt,q,expected_query_sha='f'*64))
            counts['invalid_receiver_refused']+=refuse(lambda:bridge.inspect_receiver(l,pkt,consumer='zap',schema='atlas.role_bundle.v1',source_pin=view.source_pin,chart_pin=view.chart_pin,width=256 if width==64 else 64,adapter_pin='b'*64))
            if width==512:bytes_.append(len(pkt.atlas)+len(pkt.chart))
        edit=min(allr);changed={r:set(z)for r,z in allr.items()if r!=edit};b=W(identity,1,changed);n=owner.revise(l,b,edit)
        counts['stale_bundle_refused']+=refuse(lambda:bridge.verify(n,p))
        counts['charts']+=1;cost.append(time.perf_counter()-t0);owner.retire(n)
    return dict(seed=seed,count=counts,median_dual_wire_bytes=float(np.median(bytes_)),median_end_to_end_ms=1000*float(np.median(cost)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--xml',type=Path,required=True);a=p.parse_args()
    ids,rels,edges=source(a.xml);out=[]
    for seed in (13501,13502,13503):
        out.append(run(seed,ids,edges));print(out[-1],flush=True)
        Path(__file__).with_name('A83_RESULTS.json').write_text(json.dumps(dict(scope='Actual OEWN derived C + existing Atlas envelope and HKB contract, independent HKB fixture (not native cue), metadata-only ZAP/post-CA3 references, no runtime permission',archive=PIN,source='https://en-word.net/static/english-wordnet-2025.xml.gz',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
