"""Small integration fixture receipts, no Flat owner construction or native claims."""
import argparse,base64,json,importlib.util,sys
from pathlib import Path
import numpy as np
from candidate_v10 import *
from compact_v7 import compact_inventory
from salience_fixture_v9 import Fixture,ASSETS
from lifecycle_v8 import law_sources,Config as LC

class FixtureOwner:
    """Explicit synthetic adapter owner, no native Flat."""
    def __init__(self):self.tick=0

def digest_fixture(c):return sha(canon({'fixture_tick':c.tick}))
def b64(b):return base64.b64encode(b).decode()
def bpe_fixture(f,src,scheme='v7'):
    ids,pieces=f.tokenize(src.raw);return BPEInput(src.source_id,src.revision,scheme,src.raw,ids,pieces)
def source_record(b):
    return dict(source=b.source_id,revision=b.revision,scheme=b.scheme,raw=b.raw.decode(),raw_sha=b.raw_sha,bpe_receipt=b.digest,token_ids=b.token_ids,pieces_b64=[b64(p)for p in b.pieces])
def plan_record(p):return {k:v for k,v in asdict(p).items()if not isinstance(v,bytes)}|{'receipt':p.receipt}
def transport_record(p):return {k:v for k,v in asdict(p).items()if not isinstance(v,bytes)}|{'query_b64':b64(p.query_bytes),'matched_sham_b64':b64(p.matched_sham_bytes)}
def weight_record(p):return {k:v for k,v in asdict(p).items()if not isinstance(v,bytes)}|{'weights_b64':b64(p.weights_bytes),'analog_b64':b64(p.analog_bytes),
      'weight_sham_b64':b64(p.sham_weights_bytes),'weight_sham_analog_b64':b64(p.sham_analog_bytes),'angle_sham_b64':b64(p.angle_sham_analog_bytes)}
def build(f,flags,src,*,enroll=True,weight=False,filter_subset=False,tag=''):
    c=CandidateV10(flags)
    if enroll:c.enroll_v7([s for s in compact_inventory()if s.split in ('fit','cal')],seed=3713)
    if weight:c.configure_v9('field_marker',SalienceConfig(enabled=True,seed=3713))
    b=bpe_fixture(f,src);owner=FixtureOwner()
    q=np.random.default_rng(4111).normal(size=64).astype(np.float32)
    with c.owner_scope(owner,lambda _:f.owner_sha,f.provider_sha,evidence='fixture')as o:
        tx=c.begin_source(o,b)
        ids=b.token_ids;sites=tuple(range(len(ids)))
        if filter_subset:
            # Synthetic selected list using literal native-like len>=4; NOT actual native filter receipt.
            stockset={i for i,p in zip(b.token_ids,b.pieces)if len(p.decode('utf-8','replace').strip(' .,!?;:()[]{}'))>=4}
            sites=tuple(i for i,t in enumerate(b.token_ids)if t in stockset);ids=tuple(b.token_ids[i]for i in sites)
        fp=tx.filter_plan('primary_clause',ids,sites)
        clause=None
        if tx.frame is not None:clause=tx.diagnose_clauses(((0,tx.frame.question.start),(tx.frame.question.start,tx.frame.question.end)))
        side=tx.sidecar_plan(q);wp=None;actual_pre=None
        if weight:
            w=f.receipt(src,fp.actual_sites);wp=tx.weight_plan(fp.point,w);actual_pre=wp.analog
        tp=tx.transport_plan(q);r,result=tx.physical_receipt(point=fp.point,actual_ids=fp.actual_ids,actual_sites=fp.actual_sites,actual_query=tp.query,
                  actual_pretemporal_analog=actual_pre,actual_weights=None if wp is None else wp.weights,tick_before=0,tick_after=1,eventful=True,adapter_receipt_sha=sha(canon(['fixture',tag,b.digest])))
    snap=c.snapshot();assert c.verify_snapshot(snap)
    return dict(tag=tag,flags=asdict(flags),source=source_record(b),filter=plan_record(fp),clause=None if clause is None else clause.payload,
        sidecar=dict(status=side.status,query_sha=sha(side.query_bytes),payload=side.payload,digest=side.digest),
        weight=None if wp is None else weight_record(wp),transport=transport_record(tp),
        physical=r.payload,physical_sha=r.digest,observation_result=result,observed_count=len(c._observations),snapshot_sha=snap['sha256'],snapshot_bytes=len(canon(snap)))
def v8_case(f):
    c=CandidateV10(Flags(sidecar=True,transport=True,observation=True))
    c.configure_v8(LC(enabled=True));rows=law_sources(0,{'Dawn':'direct','Night':'reverse'});c.append_v8_window(rows,0);c.append_v8_window(law_sources(1,{'Dawn':'direct','Night':'reverse'}),1)
    src=rows[0];b=bpe_fixture(f,src,'v8');q=np.ones(64,np.float32)
    with c.owner_scope(FixtureOwner(),digest_fixture,f.provider_sha,evidence='fixture')as o:
        tx=c.begin_source(o,b);p=tx.filter_plan('primary_clause',b.token_ids,tuple(range(len(b.token_ids))));s=tx.sidecar_plan(q);t=tx.transport_plan(q)
        r,st=tx.physical_receipt(point=p.point,actual_ids=p.actual_ids,actual_sites=p.actual_sites,actual_query=t.query,tick_before=0,tick_after=1,eventful=True,adapter_receipt_sha=sha(b'fixture-v8'))
    snap=c.snapshot();assert c.verify_snapshot(snap)
    return dict(tag='v8_separate_property_lifecycle',source=source_record(b),filter=plan_record(p),sidecar=s.payload,transport=transport_record(t),physical=r.payload,
                observation_result=st,snapshot_sha=snap['sha256'],snapshot_bytes=len(canon(snap)),v8_active=c._v8.summary()['active'])
def g7_case(f,src):
    # Actual pinned G7 implementation, tiny synthetic tensor bank (not actual native Flat).
    import torch
    base=Path(__file__).resolve().parent.parent
    for name,path in [('provenance',base/'blue_hmce_pole_provenance/provenance.py'),('g7_v10_audit_fixture',base/'blue_hmce_address_provenance/address_provenance.py')]:
        spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);sys.modules[name]=obj;spec.loader.exec_module(obj)
    G7=sys.modules['g7_v10_audit_fixture'].AddressProvenance
    class R:
        def __init__(self):
            q=torch.zeros(64);q[0]=1.;self.w_ca3_attractors=torch.stack((q,q));self.w_ca3_salience=torch.ones(2);self.last_top_pole_idx=1
    core=FixtureOwner();core.dendritic_plateau_readout=R()
    c=CandidateV10(Flags(address_provenance=True,observation=True));c.enroll_v7([s for s in compact_inventory()if s.split in ('fit','cal')],seed=3713)
    b=bpe_fixture(f,src)
    with c.owner_scope(core,digest_fixture,f.provider_sha,evidence='fixture')as o:
        tx=c.begin_source(o,b);fp=tx.filter_plan('primary_clause',b.token_ids,tuple(range(len(b.token_ids))))
        g=G7(core,b.raw_sha,lambda r:None);g.thread=threading.get_ident()
        p=core.dendritic_plateau_readout.w_ca3_attractors[1].clone()
        v,info=g.cleanup(lambda:(p,[(.99,p)]))
        core.last_selected_ca3_pole_indices=[0];g.telemetry(lambda vs,res:None,[v],[.99]);g.prepare_result((v,[v],None))
        bad=tx.accept_cleanup(object(),v);clone=tx.accept_cleanup(g,v.clone());addr=tx.accept_cleanup(g,v)
        assert addr.actual_selected_row==1 and not addr.output_authority and bad.actual_selected_row is None and clone.actual_selected_row is None
        t=tx.transport_plan(v.numpy());r,st=tx.physical_receipt(point=fp.point,actual_ids=fp.actual_ids,actual_sites=fp.actual_sites,
            actual_query=t.query,tick_before=0,tick_after=1,eventful=True,adapter_receipt_sha=sha(b'fixture-g7'))
        g.witness.close()
    return dict(tag='g7_live_object_fixture_only',source=source_record(b),address=asdict(addr),foreign=asdict(bad),cloned=asdict(clone),physical=r.payload,
                observation_result=st,snapshot_sha=c.snapshot()['sha256'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    f=Fixture(a.repo,a.assets,3713,'informative');rows=compact_inventory();src=rows[0];novel=next(s for s in rows if s.category=='new_ordered_role_pair');unknown=next(s for s in rows if s.category=='unknown_ref_geometry')
    cases=[
        build(f,Flags(),src,enroll=False,filter_subset=True,tag='default_stock'),
        build(f,Flags(filter=True,sidecar=True,weighting=True,weight_mode='fixed',observation=True),src,weight=True,filter_subset=True,tag='preserve_then_fixed_marker'),
        build(f,Flags(filter=True,sidecar=True,weighting=True,weight_mode='fixed',weight_control='weight_sham'),src,weight=True,filter_subset=True,tag='preserve_then_fixed_marker_weight_sham'),
        build(f,Flags(filter=True,filter_mode='sham',sidecar=True,weighting=True,weight_mode='fixed'),src,weight=True,filter_subset=True,tag='matched_g8_sham'),
        build(f,Flags(sidecar=True,transport=True),novel,tag='novel_v7_canonical'),
        build(f,Flags(sidecar=True,transport=True,transport_mode='global_sham'),novel,tag='novel_v7_global_sham'),
        build(f,Flags(filter=True,sidecar=True,transport=True,observation=True,observe_unknown=True),unknown,filter_subset=True,tag='unknown_pending_stock'),
        v8_case(f),g7_case(f,src)]
    assert len(cases[1]['filter']['actual_ids'])==len(cases[2]['filter']['actual_ids'])==len(cases[3]['filter']['actual_ids'])
    assert cases[1]['filter']['actual_sites']==cases[2]['filter']['actual_sites']
    assert cases[1]['weight']['weight_sham_b64']==cases[2]['weight']['weights_b64']
    a.out.write_text(json.dumps({'scope':'targeted exact BPE and actual G7/G8 code integration fixtures, synthetic vectors/tensor bank, no Flat owner or native efficacy','g8_sha':G8_SHA,'g7_sha':G7_SHA,'witness_sha':WITNESS_SHA,'assets_sha':ASSETS,'cases':cases},sort_keys=True,indent=2)+'\n')
    for c in cases:
        print(c['tag'],'filter',c.get('filter',{}).get('status'),'weight',(c.get('weight')or{}).get('status'),'transport',c.get('transport',{}).get('status'),
              'observation',c['observation_result'])
