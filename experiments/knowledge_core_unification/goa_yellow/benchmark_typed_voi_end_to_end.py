"""Fresh actual detached one-observation integration of exact GY33 adapter."""
import argparse,json,random
from pathlib import Path
from collections import Counter
from dataclasses import asdict,replace
from fractions import Fraction
from hashlib import sha256
from benchmark_u16_voi import load_reference,bind_hkb_read,caller_catalog_pin,OWNER,CAP,CB
from benchmark_u16_switch_cohort import prepare,resolve
from benchmark_u16_multi_removal_voi import FAMILIES
from benchmark_u16_tight_reach_voi import upper_cp,lower_cp
from experiments.knowledge_core_unification.goa_yellow.fixture_voi_action_menu import issue_fixture_action_menu,RequestedSlot
from experiments.knowledge_core_unification.goa_yellow.typed_voi_advisory import advise_current_fixture_voi
from experiments.knowledge_core_unification.goa_yellow.frozen_voi_zero_filter_shadow_guard_portable import suggest_filtered_guarded
from experiments.knowledge_core_unification.goa_yellow.proofs import Query
BASE=905101
N=768
PRIMARY=12288
CAPS=(4096,6144,8192,8600,9216)
POST_RESERVE=17+3*CAP
LEVEL=Fraction(1,320)
MODES=('filtered_static','filtered_frozen')
def prepare_arm(b,ctx,r,policy,cap,mode):
    split,provider,w,laws,scope,qs,removed,vals,sigs,candidates,before=ctx
    pin,pc=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope,budget=replace(CB,max_work_units=min(cap,CB.max_work_units)))
    requested=tuple(RequestedSlot(*k) for k in candidates)
    issue=issue_fixture_action_menu(b,w,provider,owner=OWNER,generation=w.version,context=scope,scope_version=w.scope_versions[scope],requested=requested,withheld_keys=removed,budget=min(4096,cap-pc))
    cost=pc+issue.work
    assert cost<=cap and w.version==before
    info=dict(mode=mode,cap=cap,external_pin_work=pc,issuer_work=issue.work,adviser_work=0,external=0,post_work=0,quality=None,base_quality=r['base_quality'],gain=None,suggested=None,executed=None,switched=False,qualified=False,reason=issue.status,work=cost)
    if issue.status!='advertised' or issue.authority is None:return info
    x=advise_current_fixture_voi(b,w,pin=pin,laws=laws,queries=tuple(Query(s,'h') for s in qs),menu_authority=issue.authority,policy_bytes=policy,budget=cap-cost,mode=mode)
    assert x.work<=cap-cost and x.producer_issue_work==issue.work
    assert not any((x.execution_permitted,x.hkb_write_permitted,x.source_authority,x.future_observation_verified,x.external_action_performed,x.native_authority,x.production_admitted))
    info.update(adviser_work=x.work,work=cost+x.work,reason=x.reason,status=x.status)
    if not x.actual_current_demand_checked:
        assert x.offer is None and not x.features and x.suggested_index is None
        return info
    f=tuple(a['features'] for a in r['actions'])
    ex=suggest_filtered_guarded(f,policy,learn=(mode=='filtered_frozen'))
    assert tuple(asdict(z) for z in x.features)==f
    assert (x.baseline_index,x.suggested_index,x.switched)==(ex.baseline_index,ex.suggested_index,ex.switched)
    assert x.cost.selection==ex.inference_work and x.fixture_availability_advertised
    if x.suggested_index is not None:
        assert x.features[x.suggested_index].upper>0 and x.offer is not None
        assert (x.offer.subject,x.offer.predicate,x.offer.target_type)==candidates[x.suggested_index] and x.offer.quote==17
    else:assert x.offer is None
    info.update(quality=r['base_quality'],gain=0,suggested=x.suggested_index,switched=x.switched,qualified=True)
    if x.suggested_index is not None and cap-info['work']<POST_RESERVE:
        info.update(reason='declared_post_reserve_unavailable',reserve_deferred=True)
    return info
def finish_arm(b,r,ctx,x,stats):
    if not x['qualified'] or x['suggested'] is None or x.get('reserve_deferred'):return x
    a=x['suggested']
    # Separate actual counterfactual action from the same immutable before state.
    # No previously measured outcome is accepted as actual work in this arm.
    fresh={**r,'actions':[{'features':dict(z['features'])} for z in r['actions']],'bound_errors':list(r['bound_errors'])}
    resolve(fresh,ctx,b,(a,),stats)
    assert not fresh['bound_errors']
    z=fresh['actions'][a]
    assert z['external']==17 and z['post_work']<=3*CAP
    x.update(executed=a,external=z['external'],post_work=z['post_work'],quality=z['quality'],gain=z['gain'],reason='detached_original_reveal_independently_verified',work=x['work']+z['external']+z['post_work'])
    assert x['work']<=x['cap']
    return x
def one(b,r,ctx,policy,cap,stats):
    # Both full choices sealed before either external detached observation.
    arms=[prepare_arm(b,ctx,r,policy,cap,mode) for mode in MODES]
    for x in arms:finish_arm(b,r,ctx,x,stats)
    assert ctx[2].version==ctx[-1]
    return dict(zip(MODES,arms))
def summary(rows,cap):
    chosen=[r for r in rows if r['eligible'] and str(cap) in r['caps']]
    both=[r for r in chosen if all(r['caps'][str(cap)][m]['qualified'] for m in MODES)]
    arms={m:[r['caps'][str(cap)][m] for r in chosen] for m in MODES}
    def arm(xs):
        return dict(qualified=sum(x['qualified'] for x in xs),refused=sum(not x['qualified'] for x in xs),proposed=sum(x['suggested'] is not None for x in xs),executed=sum(x['executed'] is not None for x in xs),reserve_deferred=sum(x.get('reserve_deferred',False) for x in xs),quality=sum(x['quality'] or 0 for x in xs),gain=sum(x['gain'] or 0 for x in xs),work=sum(x['work'] for x in xs),accounting={k:sum(x[k] for x in xs) for k in ('external_pin_work','issuer_work','adviser_work','external','post_work')})
    def pair(r):
        z=r['caps'][str(cap)]
        return z[MODES[0]],z[MODES[1]]
    diffs=[(r,*pair(r)) for r in both]
    switch=[(r,a,b) for r,a,b in diffs if a['executed']!=b['executed']]
    delta=[b['quality']-a['quality'] for r,a,b in diffs]
    sd=[b['quality']-a['quality'] for r,a,b in switch]
    n=len(sd);loss=sum(d<0 for d in sd);win=sum(d>0 for d in sd)
    matched=[(a,b) for r,a,b in diffs if a['quality']==b['quality']]
    mo=sum(a['work'] for a,b in matched);mn=sum(b['work'] for a,b in matched)
    family={f:dict(n=sum(r['family']==f for r,a,b in diffs),gain=sum(b['quality']-a['quality'] for r,a,b in diffs if r['family']==f),losses=sum(b['quality']<a['quality'] for r,a,b in diffs if r['family']==f)) for f in FAMILIES}
    upper=float(upper_cp(n,loss,LEVEL)); lower=float(lower_cp(n,win,LEVEL)-upper_cp(n,loss,LEVEL))
    broad=float(lower_cp(len(delta),sum(d>0 for d in delta),LEVEL)-upper_cp(len(delta),sum(d<0 for d in delta),LEVEL))
    eligibility_parity=all(a['qualified']==b['qualified'] for a,b in zip(*[arms[m] for m in MODES]))
    return dict(cap=cap,eligible=len(chosen),both_qualified=len(both),eligibility_parity=eligibility_parity,arms={m:arm(xs) for m,xs in arms.items()},gain=sum(delta),wins=sum(d>0 for d in delta),losses=sum(d<0 for d in delta),executed_switches=n,switched_wins=win,switched_losses=loss,switched_ties=n-win-loss,switched_gain=sum(sd),switched_loss_upper=upper,switched_mean_lower=lower,broad_mean_lower=broad,matched_old=mo,matched_new=mn,family=family,fixture_gate=bool(eligibility_parity and len(both)==len(chosen) and n>=26 and loss==0 and sum(sd)>=3 and upper<=.20 and all(z['gain']>=0 for z in family.values()) and (mn-mo)<=.05*mo))
def run(reference,policy_path):
    policy=Path(policy_path).read_bytes();assert sha256(policy).hexdigest()=='13381e3ff69c98353e409d468889f6c9bee0a25f13d75edd098275b9f513703b'
    core,_,bench,worlds,pins=load_reference(reference);b=bind_hkb_read(core.read)
    rows=[];qa=Counter();post=Counter()
    for i in range(N):
        seed=BASE+i*13;fam=random.Random(seed+259311).choice(FAMILIES)
        r,ctx=prepare(core,worlds,bench,b,seed,fam,True,qa)
        rec=dict(seed=seed,family=fam,eligible=r['eligible'],caps={})
        if r['eligible']:
            assert not r['bound_errors']
            rec['caps'][str(PRIMARY)]=one(b,r,ctx,policy,PRIMARY,post)
            if i<64:
                for cap in CAPS:rec['caps'][str(cap)]=one(b,r,ctx,policy,cap,post)
        rows.append(rec)
        if i%64==63:print('completed',i+1,flush=True)
    return dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('TYPED_VOI_END_TO_END_PROTOCOL.md').read_bytes()).hexdigest(),source_files=pins,policy_sha256=sha256(policy).hexdigest(),planned=N,refused=sum(not r['eligible'] for r in rows),summary={str(c):summary(rows,c) for c in (*CAPS,PRIMARY)},qa_current={k:v for k,v in qa.items() if not k.endswith('wall_ns')},qa_post={k:v for k,v in post.items() if not k.endswith('wall_ns')},rows=rows,production_admitted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for a in ('reference','policy','output'):p.add_argument('--'+a,required=True)
    a=p.parse_args();d=run(a.reference,a.policy);Path(a.output).write_text(json.dumps(d,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2))
