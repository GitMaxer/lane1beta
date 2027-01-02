"""Actual current typed fixture advisory parity, no provider reveal."""
import argparse,gzip,json,random
from pathlib import Path
from hashlib import sha256
from collections import Counter
from dataclasses import asdict
from benchmark_u16_voi import load_reference,bind_hkb_read,caller_catalog_pin,OWNER
from benchmark_u16_switch_cohort import prepare
from benchmark_u16_multi_removal_voi import FAMILIES
from frozen_voi_shadow_guard import load_frozen_guarded
from frozen_voi_zero_filter_shadow_guard import suggest_filtered_guarded
from experiments.knowledge_core_unification.goa_yellow.fixture_voi_action_menu import issue_fixture_action_menu,RequestedSlot
from experiments.knowledge_core_unification.goa_yellow.typed_voi_advisory import advise_current_fixture_voi
from experiments.knowledge_core_unification.goa_yellow.proofs import Query
CAPS=(0,64,256,512,1024,2048,2300,4096)
ARCHIVE_SHA='fd7de1e3dc3195795d95b12aae120479a306fe63fa504728700ece50b110a5f4'
SHIFT_SHA='a454b91046dba1a1690defe5fac6146d23d14efa5a4fc50fe080840750403ebd'
def load_archive(path,expected):
    raw=Path(path).read_bytes();assert sha256(raw).hexdigest()==expected
    return json.loads(gzip.decompress(raw))
def call(b,w,pin,laws,qs,a,policy,mode,budget=8192):
    return advise_current_fixture_voi(b,w,pin=pin,laws=laws,queries=tuple(Query(s,'h') for s in qs),menu_authority=a,policy_bytes=policy,budget=budget,mode=mode)
def check_result(x,expected,features,budget,mode):
    assert x.work<=budget and x.cost.work==sum(vars(x.cost).values())
    assert not any((x.execution_permitted,x.hkb_write_permitted,x.source_authority,x.future_observation_verified,x.external_action_performed,x.native_authority,x.production_admitted))
    if not x.actual_current_demand_checked:
        assert x.offer is None and x.features==() and x.suggested_index is None and x.baseline_index is None and not x.fixture_availability_advertised
        return False
    assert x.fixture_availability_advertised
    assert tuple(asdict(f) for f in x.features)==features
    assert (x.baseline_index,x.suggested_index,x.switched)==(expected.baseline_index,expected.suggested_index,expected.switched)
    assert x.cost.selection==expected.inference_work
    if x.suggested_index is not None:assert x.features[x.suggested_index].upper>0 and x.offer is not None
    else:assert x.offer is None
    return True
def run(ref,policy_path,archive_path,shift_path):
    policy=load_frozen_guarded(policy_path);ar=load_archive(archive_path,ARCHIVE_SHA);sh=load_archive(shift_path,SHIFT_SHA)
    selected=[]
    for fam in FAMILIES:
        selected.extend(('archived',r['seed'],fam,True,r) for r in [x for x in ar['rows'] if x['eligible'] and x['family']==fam][:16])
    present={r[1] for r in selected}
    for r in ar['rows']:
        if r['eligible'] and r['choices_before_outcome']['filter_static']!=r['choices_before_outcome']['guarantee'] and r['seed'] not in present:
            selected.append(('targeted_prior',r['seed'],r['family'],True,r));present.add(r['seed'])
    r=next(r for r in sh['rows'] if r['seed']==759031)
    selected.append(('targeted_prior',r['seed'],r['family'],True,r))
    for i in range(64):
        seed=791101+13*i;fam=random.Random(seed+259311).choice(FAMILIES)
        selected.append(('fresh',seed,fam,i>=32,None))
    core,_,bench,worlds,pins=load_reference(ref);b=bind_hkb_read(core.read);rows=[];cap_done=set()
    for part,seed,fam,shift,old in selected:
        r,ctx=prepare(core,worlds,bench,b,seed,fam,shift,Counter())
        if not r['eligible']:
            rows.append(dict(part=part,seed=seed,family=fam,eligible=False));continue
        split,provider,w,laws,scope,qs,removed,vals,sigs,candidates,before=ctx
        features=tuple(a['features'] for a in r['actions'])
        if old is not None:assert list(features)==[a['features'] for a in old['actions']]
        pin,external_pin_work=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope)
        req=tuple(RequestedSlot(*k) for k in candidates)
        mi=issue_fixture_action_menu(b,w,provider,owner=OWNER,generation=w.version,context=scope,scope_version=w.scope_versions[scope],requested=req,withheld_keys=removed,budget=4096)
        assert mi.status=='advertised' and mi.authority is not None
        rec=dict(part=part,seed=seed,family=fam,shift=shift,eligible=True,external_pin_work=external_pin_work,producer_issue_work=mi.work,modes={})
        for mode,learn in (('filtered_static',False),('filtered_frozen',True)):
            e=suggest_filtered_guarded(features,policy,learn=learn)
            x=call(b,w,pin,laws,qs,mi.authority,policy,mode)
            assert check_result(x,e,features,8192,mode),(part,seed,x.status,x.reason)
            c=x.cost;assert c.catalog+c.logical+c.question_menu==r['base_work']
            assert (c.cheap_features,c.rich_features,c.bound_features)==(r['cheap_fee'],r['rich_fee'],r['bound_fee'])
            assert x.producer_issue_work==mi.work
            rec['modes'][mode]=dict(status=x.status,reason=x.reason,switched=x.switched,baseline=x.baseline_index,suggested=x.suggested_index,work=x.work,cost=asdict(c),reference_base_work=r['base_work'])
        if part in ('archived','fresh') and (part,fam) not in cap_done:
            cap_done.add((part,fam));rec['cap_lattice']={}
            e=suggest_filtered_guarded(features,policy,learn=True)
            for cap in CAPS:
                x=call(b,w,pin,laws,qs,mi.authority,policy,'filtered_frozen',cap)
                ok=check_result(x,e,features,cap,'filtered_frozen')
                rec['cap_lattice'][str(cap)]=dict(status=x.status,reason=x.reason,work=x.work,qualified=ok)
        assert w.version==before
        rows.append(rec)
    summary={}
    for part in ('archived','targeted_prior','fresh'):
        rs=[x for x in rows if x['part']==part];ok=[x for x in rs if x['eligible']]
        summary[part]=dict(planned=len(rs),eligible=len(ok),refused=len(rs)-len(ok),modes={mode:dict(parity=len(ok),work=sum(r['modes'][mode]['work'] for r in ok),switched=sum(r['modes'][mode]['switched'] for r in ok),extra_independent_demand_work=sum(r['modes'][mode]['cost']['independent_demand'] for r in ok)) for mode in ('filtered_static','filtered_frozen')},issuer_work=sum(r['producer_issue_work'] for r in ok))
    capstats={str(c):dict(attempts=sum(str(c) in r.get('cap_lattice',{}) for r in rows),qualified=sum(r.get('cap_lattice',{}).get(str(c),{}).get('qualified',False) for r in rows)) for c in CAPS}
    return dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('TYPED_VOI_ADVISORY_PROTOCOL.md').read_bytes()).hexdigest(),module_sha256={f:sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in ('typed_voi_advisory.py','fixture_voi_action_menu.py')},source_files=pins,summary=summary,capstats=capstats,rows=rows,provider_reveals=0,production_admitted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--policy',required=True);p.add_argument('--archive',required=True);p.add_argument('--shift',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    d=run(a.reference,a.policy,a.archive,a.shift);Path(a.output).write_text(json.dumps(d,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2))
