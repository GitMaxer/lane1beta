"""A99 common source-current packet across actual observed geometry types.
Independent HKB query fixtures, no actual HKB/ZAP/postCA3 execution.
"""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import Query,LABELS
from .benchmark_typed_neighborhood_atlas import source,groups
from .benchmark_hierarchical_atlas import PIN as OEWN_PIN
from .benchmark_nested_typed_lifecycle import W,refuse
from .benchmark_hapt_atlas import load as hapt_load,PHRASES,HAPT_SHA
from .benchmark_prefix_forecast_atlas import features
from .benchmark_wisdm_gravity_transport import load as wisdm_load,PIN
from .benchmark_spherical_source_chart import chart_from
from .learned_phase_chart import LearnedPhaseChart,PhaseObservation
from .spherical_source_chart import DirectionObservation
from .nested_typed_owner import NestedTypedOwner
from .continuous_atlas_owner import ContinuousAtlasOwner
from .spatial_geometry_bridge import SpatialPacket,SpatialGeometryBridge

def check(bridge,l,counts):
    p=bridge.issue(l);assert bridge.verify(l,p.wire())==p
    counts['current_packets']+=1
    # Independent API fixture; cue not read or generated from geometry.
    q=dict(version='hkb.query.v1',scope=p.scope,context=p.context,time=0,provenance=p.source_pin,cue64=[.125]*64,micro={LABELS[0]:[.25,.25,.5]},uncertain=False,orientations=[dict(predicate='observed_relation',from_role='source',identity=p.identity,to_role='target',confidence=.75)])
    raw=json.dumps(q).encode();pin=hashlib.sha256(raw).hexdigest();before=Query.parse(raw).wire()
    r=bridge.inspect_hkb(l,p,raw,expected_query_sha=pin)
    assert r.status=='separate_geometry_only'and Query.parse(raw).wire()==before and not r.execution_permitted
    counts['hkb_fixtures']+=1
    for consumer in ('zap','post_ca3'):
        r=bridge.inspect_receiver(l,p,consumer=consumer,schema='atlas.spatial.v1',source_pin=p.source_pin,chart_pin=p.chart_pin,width=p.width,kind=p.kind,adapter_pin='d'*64)
        assert not r.authority and not r.execution_permitted;counts['metadata_refs']+=1
    q['uncertain']=True;bad=json.dumps(q).encode()
    counts['bad_hkb_refused']+=refuse(lambda:bridge.inspect_hkb(l,p,bad,expected_query_sha=hashlib.sha256(bad).hexdigest()))
    return p
def run(seed,typed,phase,sphere,model,spchart):
    rng=np.random.default_rng(seed);to=NestedTypedOwner();co=ContinuousAtlasOwner();tb=SpatialGeometryBridge(to,context='atlas');cb=SpatialGeometryBridge(co,context='atlas')
    counts={k:0 for k in ('current_packets','hkb_fixtures','metadata_refs','bad_hkb_refused','stale_refused','cross_type_refused','exact_prefix','candidate_refused')}
    packets={};sizes={};t0=time.perf_counter()
    # Actual OEWN observed roles.
    for h,z in typed:
        w=W(str(h),0,z);l=to.register(w,seed);a=check(tb,l,counts);l2=to.extend(l);p=check(tb,l2,counts)
        assert a.payload==p.payload[:256];counts['exact_prefix']+=1;counts['stale_refused']+=refuse(lambda:tb.verify(l2,a))
        packets['typed']=(tb,l2,p);sizes['typed']=len(p.wire())
    # Actual HAPT prefix. Numerical staged coordinate change uses true
    # observed coordinates from neighboring source, not a physical event.
    for i,(ident,x) in enumerate(phase):
        a=PhaseObservation.from_values(ident,0,HAPT_SHA,x);l=co.register('HAPT',model,a);p=check(cb,l,counts)
        q=x.copy();q[1:4]=phase[(i+1)%len(phase)][1][1:4]
        if np.array_equal(x.astype(np.float32),q.astype(np.float32)):continue
        n=PhaseObservation.from_values(ident,1,HAPT_SHA,q);m=co.revise(l,n);z=check(cb,m,counts)
        counts['stale_refused']+=refuse(lambda:cb.verify(m,p));packets['phase']=(cb,m,z);sizes['phase']=len(z.wire())
    # Actual measured WISDM atoms, constructed two-point mixture.
    from scipy.spatial.transform import Rotation
    for i,(ident,point,amp) in enumerate(sphere):
        ident2,p2,a2=sphere[(i+1)%len(sphere)];atoms=tuple(sorted(((ident,point,amp),(ident2,p2,a2))))
        o=DirectionObservation('mixture-'+ident,0,PIN,atoms);l=co.register('WISDM',spchart,o);a=check(cb,l,counts)
        m=co.extend(l);b=check(cb,m,counts);assert a.payload==b.payload[:256];counts['exact_prefix']+=1
        counts['stale_refused']+=refuse(lambda:cb.verify(m,a));r=co.rotate_candidate(m,Rotation.from_rotvec([.2,-.1,.3]))
        counts['candidate_refused']+=refuse(lambda:cb.verify(m,r))
        n=DirectionObservation(o.identity,1,PIN,(atoms[0],));z=co.revise(m,n,atom_id=atoms[1][0]);q=check(cb,z,counts)
        counts['stale_refused']+=refuse(lambda:cb.verify(z,b));packets['sphere']=(cb,z,q);sizes['sphere']=len(q.wire())
    for name,(bridge,l,p)in packets.items():
        for other,(b,m,q)in packets.items():
            if name!=other:counts['cross_type_refused']+=refuse(lambda:bridge.verify(l,q))
    return dict(seed=seed,count=counts,packet_bytes=sizes,elapsed=time.perf_counter()-t0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--xml',type=Path,required=True);p.add_argument('--hapt',type=Path,required=True);p.add_argument('--wisdm',type=Path,required=True);a=p.parse_args()
    ids,rels,edges=source(a.xml);tg=groups(edges);eligible=sorted(k for k,v in tg.items()if 2<=len(v)<=24)
    events,users=hapt_load(a.hapt);records=[(u,k,events[u,k])for u in users for k in PHRASES if len(events[u,k]['motion'])>=110]
    rec,_=wisdm_load(a.wisdm)
    a89=json.loads(Path(__file__).with_name('A89_RESULTS.json').read_text());a93b=Path(__file__).with_name('A93_RESULTS.json').read_bytes();a93=json.loads(a93b);out=[]
    for i,seed in enumerate((14701,14702,14703)):
        rng=np.random.default_rng(seed);r=a89['rows'][i];learned=next(x for x in r['rows']if x['mode']==r['selected'])
        # Published calibration artifact binding, no independent source auth.
        cp=hashlib.sha256(json.dumps(dict(artifact=hashlib.sha256(Path(__file__).with_name('A89_RESULTS.json').read_bytes()).hexdigest(),seed=r['seed']),sort_keys=True).encode()).hexdigest()
        model=LearnedPhaseChart.from_model(HAPT_SHA,cp,r['selected'],r['seed'],learned['model'])
        sp=chart_from(a93['rows'][2*i],hashlib.sha256(a93b).hexdigest())
        ts=[(ids[k] if isinstance(ids,list)else str(k),tg[int(k)])for k in rng.choice(eligible,24,replace=False)]
        hs=[]
        for j in rng.choice(len(records),24,replace=False):
            u,k,e=records[j];f=features(e,np.random.default_rng(seed));x=np.r_[f['first'][:7],f['first'][28:40]];hs.append((e['source'],x))
        ws=[]
        for j in rng.choice(len(rec),24,replace=False):
            r=rec[j];ws.append((f'{r[0]}/{r[1]}/{r[2]}',tuple(map(float,r[4][0])),float(r[4][2]/9.81)))
        out.append(run(seed,ts,hs,ws,model,sp));print(out[-1],flush=True)
        Path(__file__).with_name('A99_RESULTS.json').write_text(json.dumps(dict(scope='Actual OEWN/HAPT/WISDM source geometries unified current exact spatial packet; independent synthetic HKB query fixtures, metadata-only ZAP/post-CA3; no runtime execution',sources=[OEWN_PIN,HAPT_SHA,PIN],rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
