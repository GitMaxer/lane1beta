"""Fresh detached actual typed adviser shared declaration/resource gate E2E."""
import argparse,json,random
from pathlib import Path
from collections import Counter
from dataclasses import replace,asdict
from hashlib import sha256
from fractions import Fraction
from benchmark_u16_voi import load_reference,bind_hkb_read,caller_catalog_pin,OWNER,CB,read,question_menu,reveal,literal
from benchmark_u16_switch_cohort import prepare
from benchmark_u16_multi_removal_voi import FAMILIES
from benchmark_u16_tight_reach_voi import upper_cp,lower_cp,check_receipt
from experiments.knowledge_core_unification.goa_yellow.fixture_voi_action_menu import issue_fixture_action_menu,RequestedSlot
from experiments.knowledge_core_unification.goa_yellow.typed_voi_advisory import advise_current_fixture_voi
from experiments.knowledge_core_unification.goa_yellow.typed_advisory_budgeted import advise_budgeted_fixture_voi,advise_shared_fixture_voi
from experiments.knowledge_core_unification.goa_yellow.typed_voi_post_shared import read_typed_post_shared,SHARED_ACTION_RESERVE,SHARED_POST_RESERVE
from experiments.knowledge_core_unification.goa_yellow.frozen_voi_zero_filter_shadow_guard_portable import suggest_filtered_guarded
from experiments.knowledge_core_unification.goa_yellow.proofs import Query
BASE=971101;N=768;PRIMARY=3072;CAPS=(2816,2944,3008,3200,3840,4096)
MODES=('original_static','original_frozen','original_budgeted','shared_static','shared_frozen','shared_budgeted')
LEVEL=Fraction(1,320)
def prepare_arm(b,ctx,r,policy,cap,mode):
    split,provider,w,laws,scope,qs,removed,vals,sigs,candidates,before=ctx
    pin,pc=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope,budget=replace(CB,max_work_units=min(cap,CB.max_work_units)))
    requested=tuple(RequestedSlot(*k) for k in candidates)
    issue=issue_fixture_action_menu(b,w,provider,owner=OWNER,generation=w.version,context=scope,scope_version=w.scope_versions[scope],requested=requested,withheld_keys=removed,budget=min(4096,cap-pc))
    cost=pc+issue.work
    x=dict(mode=mode,cap=cap,external_pin_work=pc,issuer_work=issue.work,adviser_work=0,external=0,post_work=0,quality=None,base_quality=r['base_quality'],gain=None,suggested=None,executed=None,switched=False,qualified=False,post_qualified=False,post_failure=False,reason=issue.status,work=cost,used=None,grant_decision=None)
    if issue.status!='advertised' or issue.authority is None:return x
    kw=dict(pin=pin,laws=laws,queries=tuple(Query(s,'h') for s in qs),menu_authority=issue.authority,policy_bytes=policy,budget=cap-cost)
    if mode.startswith('original') and mode!='original_budgeted':
        used='filtered_static' if mode.endswith('static') else 'filtered_frozen'
        z=advise_current_fixture_voi(b,w,**kw,mode=used);postok=z.actual_current_demand_checked and z.suggested_index is not None and cap-cost-z.work>=SHARED_ACTION_RESERVE
    else:
        if mode=='original_budgeted':v=advise_budgeted_fixture_voi(b,w,**kw,post_grant=SHARED_ACTION_RESERVE)
        else:v=advise_shared_fixture_voi(b,w,**kw,post_grant=SHARED_ACTION_RESERVE,mode='filtered_static' if mode.endswith('static') else 'filtered_frozen' if mode.endswith('frozen') else 'budget_admissible')
        z=v.advice;used=v.used_mode;postok=v.post_admissible;x['grant_decision']=asdict(v.grant_decision) if v.grant_decision else None
        assert v.legacy_standalone_equivalent_feature==mode.startswith('shared')
    assert z.work<=cap-cost and z.producer_issue_work==issue.work and not any((z.execution_permitted,z.hkb_write_permitted,z.source_authority,z.future_observation_verified,z.external_action_performed,z.native_authority,z.production_admitted))
    x.update(adviser_work=z.work,work=cost+z.work,reason=z.reason,status=z.status,used=used,adviser_accounting=asdict(z.cost))
    if not z.actual_current_demand_checked:
        assert not z.features and z.suggested_index is None and z.offer is None and not postok
        return x
    f=tuple(a['features'] for a in r['actions']);expected=suggest_filtered_guarded(f,policy,learn=(used=='filtered_frozen'))
    assert tuple(asdict(k) for k in z.features)==f
    assert (z.baseline_index,z.suggested_index,z.switched)==(expected.baseline_index,expected.suggested_index,expected.switched)
    assert z.cost.selection==expected.inference_work
    x.update(quality=r['base_quality'],gain=0,suggested=z.suggested_index,switched=z.switched,qualified=True,post_qualified=True)
    if z.suggested_index is not None:
        assert z.features[z.suggested_index].upper>0 and z.offer is not None and z.offer.quote==17
        assert (z.offer.subject,z.offer.predicate,z.offer.target_type)==candidates[z.suggested_index]
        if not postok:
            x.update(reason='declared_shared_post_reserve_unavailable',reserve_deferred=True)
    else:assert z.offer is None and not postok
    return x
def finish(b,r,ctx,x,stats):
    if not x['qualified'] or x['suggested'] is None or x.get('reserve_deferred'):return
    split,provider,w,laws,scope,qs,removed,vals,sigs,cands,before=ctx;a=x['suggested'];key=cands[a]
    row,=provider.lookup(scope,key[0],key[1]);assert row.key in removed
    nw,ext,wall=reveal(provider,w,scope,key);assert nw is not None and len(nw.records)==len(w.records)+1 and nw.records[row.key]==row and nw.lookup(scope,key[0],key[1])==(row,) and all(nw.scope_versions[s]==v for l in laws for s,v in l.fit_versions) and w.version==before
    post=read_typed_post_shared(b,nw,owner=OWNER,context=scope,laws=laws,queries=tuple(Query(s,'h') for s in qs),budget=SHARED_POST_RESERVE)
    assert x['work']+ext+post.work<=x['cap'] and not any((post.execution_permitted,post.write_permitted,post.source_authority,post.native_authority,post.production_admitted))
    x.update(executed=a,external=ext,post_work=post.work,post_accounting=asdict(post.cost),work=x['work']+ext+post.work,post_qualified=post.qualified,post_failure=not post.qualified,reason=post.reason)
    stats['actions']+=1;stats['revision_wall_ns']+=wall;stats['max_total']=max(stats['max_total'],x['work'])
    if not post.qualified:
        assert not post.results;x.update(quality=None,gain=None);stats['post_failures']+=1;return
    vector=[]
    for i,(s,q) in enumerate(zip(qs,post.results)):
        assert (q.status,q.values)==literal(nw,laws,scope,Query(s,'h'))
        sig,vs,ok=check_receipt(nw,scope,s,laws,q,stats);assert ok
        if key[:2] not in sigs[i]:assert sig==sigs[i] and vs==vals[i]
        vector.append(vs);stats['queries']+=1
    quality=sum(map(bool,vector));truth={f.subject:f.obj for f in split.hidden if f.scope==scope}
    assert sum(v==(truth[s],) for s,v in zip(qs,vector))==quality
    gain=quality-r['base_quality'];f=r['actions'][a]['features'];assert f['guaranteed']<=gain<=f['upper']<=f['reach']
    x.update(quality=quality,gain=gain)
def one(b,r,ctx,policy,cap,stats):
    arms={m:prepare_arm(b,ctx,r,policy,cap,m) for m in MODES}
    # All choices sealed before any provider reveal. Exact feature parity
    # established against original actual prepare, no supplied predictor.
    for stem in ('original','shared'):
        st,fr,gate=(arms[stem+'_'+m] for m in ('static','frozen','budgeted'))
        if st['qualified']:
            assert gate['qualified']
            if st['suggested'] is not None and not st.get('reserve_deferred'):
                assert not gate.get('reserve_deferred');stats['otherwise_feasible_static_checks']+=1
            ch=fr if gate['used']=='filtered_frozen' else st
            assert ch['qualified'] and gate['suggested']==ch['suggested'] and gate['adviser_work']==ch['adviser_work'];stats['gate_exact_mode_parity']+=1
    for m in ('static','frozen'):
        a,b0=arms['original_'+m],arms['shared_'+m]
        if a['qualified'] and b0['qualified']:
            assert a['adviser_work']-b0['adviser_work']==832 and a['suggested']==b0['suggested'];stats['shared_pre_post_parity']+=1
    for x in arms.values():finish(b,r,ctx,x,stats)
    assert ctx[2].version==ctx[-1]
    return arms
def summary(rows,cap):
    chosen=[r for r in rows if r['eligible'] and str(cap) in r['caps']]
    arms={m:[r['caps'][str(cap)][m] for r in chosen] for m in MODES}
    def arm(xs):return dict(qualified=sum(x['qualified'] for x in xs),post_qualified=sum(x['post_qualified'] for x in xs),post_failures=sum(x['post_failure'] for x in xs),proposed=sum(x['suggested'] is not None for x in xs),executed=sum(x['executed'] is not None for x in xs),deferred=sum(x.get('reserve_deferred',False) for x in xs),quality=sum(x['quality'] or 0 for x in xs),work=sum(x['work'] for x in xs),used=dict(Counter(x['used'] for x in xs)),adviser_work=sum(x['adviser_work'] for x in xs),post_work=sum(x['post_work'] for x in xs))
    def compare(m,n):
        both=[r for r in chosen if all(r['caps'][str(cap)][k]['qualified'] and r['caps'][str(cap)][k]['post_qualified'] for k in (m,n))]
        diffs=[(r,r['caps'][str(cap)][m],r['caps'][str(cap)][n]) for r in both]
        delta=[b['quality']-a['quality'] for r,a,b in diffs];sw=[b['quality']-a['quality'] for r,a,b in diffs if a['executed']!=b['executed']]
        loss=sum(d<0 for d in sw);win=sum(d>0 for d in sw);upper=float(upper_cp(len(sw),loss,LEVEL));low=float(lower_cp(len(sw),win,LEVEL)-upper_cp(len(sw),loss,LEVEL));broad=float(lower_cp(len(delta),sum(v>0 for v in delta),LEVEL)-upper_cp(len(delta),sum(v<0 for v in delta),LEVEL))
        matched=[(a,b) for r,a,b in diffs if a['quality']==b['quality']];old=sum(a['work'] for a,b in matched);new=sum(b['work'] for a,b in matched)
        by={f:dict(n=sum(r['family']==f for r,a,b in diffs),gain=sum(b['quality']-a['quality'] for r,a,b in diffs if r['family']==f),losses=sum(b['quality']<a['quality'] for r,a,b in diffs if r['family']==f)) for f in FAMILIES}
        parity=all(a['qualified']==b['qualified'] and a['post_qualified']==b['post_qualified'] for a,b in zip(arms[m],arms[n]))
        return dict(both_qualified=len(both),parity=parity,gain=sum(delta),wins=sum(d>0 for d in delta),losses=sum(d<0 for d in delta),executed_switches=len(sw),switched_wins=win,switched_losses=loss,switched_ties=len(sw)-win-loss,loss_upper=upper,switched_mean_lower=low,broad_mean_lower=broad,matched_old=old,matched_new=new,family=by,gate=bool(parity and len(both)==len(chosen) and len(sw)>=26 and loss==0 and sum(sw)>=3 and upper<=.2 and all(v['gain']>=0 for v in by.values()) and (new-old)<=.05*old))
    return dict(cap=cap,eligible=len(chosen),arms={m:arm(v) for m,v in arms.items()},comparisons={m+'__'+n:compare(m,n) for m,n in (('shared_static','shared_budgeted'),('shared_static','shared_frozen'),('shared_frozen','shared_budgeted'),('original_static','original_budgeted'),('original_static','original_frozen'),('original_frozen','original_budgeted'),('original_static','shared_budgeted'),('original_frozen','shared_budgeted'))})
def run(reference,policy_path):
    policy=Path(policy_path).read_bytes();assert sha256(policy).hexdigest()=='13381e3ff69c98353e409d468889f6c9bee0a25f13d75edd098275b9f513703b'
    core,_,bench,worlds,pins=load_reference(reference);b=bind_hkb_read(core.read);rows=[];qa=Counter();post=Counter()
    for i in range(N):
        seed=BASE+i*13;fam=random.Random(seed+259311).choice(FAMILIES);r,ctx=prepare(core,worlds,bench,b,seed,fam,True,qa)
        x=dict(seed=seed,family=fam,eligible=r['eligible'],caps={})
        if r['eligible']:
            assert not r['bound_errors'];x['caps'][str(PRIMARY)]=one(b,r,ctx,policy,PRIMARY,post)
            if i<64:
                for cap in CAPS:x['caps'][str(cap)]=one(b,r,ctx,policy,cap,post)
        rows.append(x)
        if i%64==63:print('completed',i+1,flush=True)
    return dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('TYPED_ADVISORY_BUDGETED_PROTOCOL.md').read_bytes()).hexdigest(),source_files=pins,policy_sha256=sha256(policy).hexdigest(),planned=N,refused=sum(not r['eligible'] for r in rows),summary={str(c):summary(rows,c) for c in (*CAPS,PRIMARY)},qa_current={k:v for k,v in qa.items() if not k.endswith('wall_ns')},qa_post={k:v for k,v in post.items() if not k.endswith('wall_ns')},rows=rows,production_admitted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for a in ('reference','policy','output'):p.add_argument('--'+a,required=True)
    a=p.parse_args();d=run(a.reference,a.policy);Path(a.output).write_text(json.dumps(d,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2))
