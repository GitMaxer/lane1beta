"""Fresh actual detached one-observation E2E with shared current declaration."""
import argparse,json,random
from pathlib import Path
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from time import perf_counter_ns
from benchmark_u16_voi import load_reference,bind_hkb_read,read,question_menu,reveal,literal,OWNER
from benchmark_u16_switch_cohort import prepare
from benchmark_u16_multi_removal_voi import FAMILIES
from benchmark_u16_tight_reach_voi import upper_cp,lower_cp,check_receipt
from benchmark_typed_voi_end_to_end import prepare_arm,MODES
from experiments.knowledge_core_unification.goa_yellow.typed_voi_post_bound import (read_typed_post_bounded,POST_WORK_RESERVE as FULL_POST_RESERVE,ACTION_RESERVE as FULL_ACTION_RESERVE,GUARD_GRANT)
from experiments.knowledge_core_unification.goa_yellow.typed_voi_post_shared import (read_typed_post_shared,SHARED_ACTION_RESERVE as ACTION_RESERVE,SHARED_POST_RESERVE as POST_WORK_RESERVE)
from experiments.knowledge_core_unification.goa_yellow.proofs import Query
BASE=951101;N=768;PRIMARY=4096;CAPS=(3072,3584,3840,5120);LEVEL=Fraction(1,320)
def new_arm(b,r,ctx,policy,cap,mode):
    x=prepare_arm(b,ctx,r,policy,cap,mode)
    x['old_reserve_would_defer']=x.pop('reserve_deferred',False)
    x['nonshared_reserve_would_defer']=bool(x['qualified'] and x['suggested'] is not None and cap-x['work']<FULL_ACTION_RESERVE)
    x.update(post_qualified=x['qualified'],post_failure=False,post_guard=0,post_shared_declaration=0,post_subject_checks=0,post_logical=0,post_menu=0,post_final=0)
    if x['qualified'] and x['suggested'] is not None:
        if cap-x['work']<ACTION_RESERVE:
            x.update(reason='bounded_post_reserve_unavailable',reserve_deferred=True)
        else:x.update(reason='bounded_post_reserve_available')
    return x
def finish(b,r,ctx,x,stats,parity=False):
    if not x['qualified'] or x['suggested'] is None or x.get('reserve_deferred'):return
    split,provider,w,laws,scope,qs,removed,vals,sigs,cands,before=ctx;a=x['suggested'];key=cands[a]
    row,=provider.lookup(scope,key[0],key[1]);assert row.key in removed
    nw,ext,wall=reveal(provider,w,scope,key);assert nw is not None
    # Actual pinned immutable Map.revise(add=one) semantics. No full map scan
    # in reserve, guard, selector or transition check; external fixture rebuild
    # separately recorded wall only. New actual row and fit scopes checked.
    assert len(nw.records)==len(w.records)+1 and nw.records[row.key]==row and nw.lookup(scope,key[0],key[1])==(row,) and all(nw.scope_versions[s]==v for l in laws for s,v in l.fit_versions) and w.version==before
    post=read_typed_post_shared(b,nw,owner=OWNER,context=scope,laws=laws,queries=tuple(Query(s,'h') for s in qs),budget=POST_WORK_RESERVE)
    assert post.work<=POST_WORK_RESERVE and x['work']+ext+post.work<=x['cap'] and not any((post.execution_permitted,post.write_permitted,post.source_authority,post.native_authority,post.production_admitted))
    x.update(executed=a,external=ext,post_work=post.work,post_guard=post.cost.shape_guard,post_shared_declaration=post.cost.shared_declaration,post_subject_checks=post.cost.subject_checks,post_logical=post.cost.logical,post_menu=post.cost.menu,post_final=post.cost.final,work=x['work']+ext+post.work,post_qualified=post.qualified,post_failure=not post.qualified,reason=post.reason)
    stats['actions']+=1;stats['revision_wall_ns']+=wall;stats['post_work']+=post.work;stats['max_post_work']=max(stats['max_post_work'],post.work);stats['max_guard']=max(stats['max_guard'],post.cost.shape_guard)
    if not post.qualified:
        assert not post.results
        x.update(quality=None,gain=None)
        stats['post_failures']+=1;return
    assert len(post.results)==3
    if parity:
        old_post=read_typed_post_bounded(b,nw,owner=OWNER,context=scope,laws=laws,queries=tuple(Query(s,'h') for s in qs),budget=FULL_POST_RESERVE)
        assert old_post.qualified and len(old_post.results)==3
        assert tuple(q.primary for q in old_post.results)==tuple(q.primary for q in post.results)
        assert old_post.work-post.work==912
        stats['paired_original_post_actions']+=1;stats['paired_original_post_work']+=old_post.work;stats['paired_shared_post_work']+=post.work
    vector=[]
    for i,(s,q) in enumerate(zip(qs,post.results)):
        assert (q.status,q.values)==literal(nw,laws,scope,Query(s,'h'))
        sig,vs,ok=check_receipt(nw,scope,s,laws,q,stats);assert ok
        if key[:2] not in sigs[i]:assert sig==sigs[i] and vs==vals[i]
        if parity:
            old,p,pc=read(b,nw,laws,scope,Query(s,'h'));assert q.primary==old.primary and q.status==old.status and q.values==old.values and pc+question_menu(nw,scope,q)[1]<=655
            stats['exact_original_parity']+=1
        vector.append(vs);stats['queries']+=1
    quality=sum(map(bool,vector));truth={f.subject:f.obj for f in split.hidden if f.scope==scope}
    assert sum(v==(truth[s],) for s,v in zip(qs,vector))==quality
    gain=quality-r['base_quality'];f=r['actions'][a]['features'];assert f['guaranteed']<=gain<=f['upper']<=f['reach']
    x.update(quality=quality,gain=gain)
def one(b,r,ctx,policy,cap,stats,parity):
    arms=[new_arm(b,r,ctx,policy,cap,m) for m in MODES]
    for x in arms:finish(b,r,ctx,x,stats,parity)
    assert ctx[2].version==ctx[-1]
    return dict(zip(MODES,arms))
def summary(rows,cap):
    chosen=[r for r in rows if r['eligible'] and str(cap) in r['caps']]
    both=[r for r in chosen if all(r['caps'][str(cap)][m]['qualified'] and r['caps'][str(cap)][m]['post_qualified'] for m in MODES)]
    arms={m:[r['caps'][str(cap)][m] for r in chosen] for m in MODES}
    def arm(xs):return dict(qualified=sum(x['qualified'] for x in xs),post_qualified=sum(x['post_qualified'] for x in xs),post_failures=sum(x['post_failure'] for x in xs),proposed=sum(x['suggested'] is not None for x in xs),executed=sum(x['executed'] is not None for x in xs),reserve_deferred=sum(x.get('reserve_deferred',False) for x in xs),old_reserve_would_defer=sum(x['old_reserve_would_defer'] for x in xs),nonshared_reserve_would_defer=sum(x['nonshared_reserve_would_defer'] for x in xs),quality=sum(x['quality'] or 0 for x in xs),gain=sum(x['gain'] or 0 for x in xs),work=sum(x['work'] for x in xs),accounting={k:sum(x[k] for x in xs) for k in ('external_pin_work','issuer_work','adviser_work','external','post_guard','post_shared_declaration','post_subject_checks','post_logical','post_menu','post_final')})
    pair=lambda r:tuple(r['caps'][str(cap)][m] for m in MODES)
    diffs=[(r,*pair(r)) for r in both];switch=[(r,a,b) for r,a,b in diffs if a['executed']!=b['executed']]
    delta=[b['quality']-a['quality'] for r,a,b in diffs];sd=[b['quality']-a['quality'] for r,a,b in switch]
    n=len(sd);loss=sum(d<0 for d in sd);win=sum(d>0 for d in sd);matched=[(a,b) for r,a,b in diffs if a['quality']==b['quality']]
    mo=sum(a['work'] for a,b in matched);mn=sum(b['work'] for a,b in matched)
    family={f:dict(n=sum(r['family']==f for r,a,b in diffs),gain=sum(b['quality']-a['quality'] for r,a,b in diffs if r['family']==f),losses=sum(b['quality']<a['quality'] for r,a,b in diffs if r['family']==f)) for f in FAMILIES}
    upper=float(upper_cp(n,loss,LEVEL));lower=float(lower_cp(n,win,LEVEL)-upper_cp(n,loss,LEVEL));broad=float(lower_cp(len(delta),sum(d>0 for d in delta),LEVEL)-upper_cp(len(delta),sum(d<0 for d in delta),LEVEL))
    parity=all(a['qualified']==b['qualified'] and a['post_qualified']==b['post_qualified'] for a,b in zip(*[arms[m] for m in MODES]))
    return dict(cap=cap,eligible=len(chosen),both_qualified=len(both),eligibility_parity=parity,arms={m:arm(xs) for m,xs in arms.items()},gain=sum(delta),wins=sum(d>0 for d in delta),losses=sum(d<0 for d in delta),executed_switches=n,switched_wins=win,switched_losses=loss,switched_ties=n-win-loss,switched_gain=sum(sd),switched_loss_upper=upper,switched_mean_lower=lower,broad_mean_lower=broad,matched_old=mo,matched_new=mn,family=family,fixture_gate=bool(parity and len(both)==len(chosen) and n>=26 and loss==0 and sum(sd)>=3 and upper<=.20 and all(z['gain']>=0 for z in family.values()) and (mn-mo)<=.05*mo))
def run(reference,policy_path):
    policy=Path(policy_path).read_bytes();assert sha256(policy).hexdigest()=='13381e3ff69c98353e409d468889f6c9bee0a25f13d75edd098275b9f513703b'
    core,_,bench,worlds,pins=load_reference(reference);b=bind_hkb_read(core.read);rows=[];qa=Counter();post=Counter()
    for i in range(N):
        seed=BASE+i*13;fam=random.Random(seed+259311).choice(FAMILIES);r,ctx=prepare(core,worlds,bench,b,seed,fam,True,qa)
        rec=dict(seed=seed,family=fam,eligible=r['eligible'],caps={})
        if r['eligible']:
            assert not r['bound_errors']
            rec['caps'][str(PRIMARY)]=one(b,r,ctx,policy,PRIMARY,post,i<64)
            if i<64:
                for cap in CAPS:rec['caps'][str(cap)]=one(b,r,ctx,policy,cap,post,False)
        rows.append(rec)
        if i%64==63:print('completed',i+1,flush=True)
    return dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('TYPED_POST_SHARED_PROTOCOL.md').read_bytes()).hexdigest(),source_files=pins,policy_sha256=sha256(policy).hexdigest(),planned=N,refused=sum(not r['eligible'] for r in rows),action_reserve=ACTION_RESERVE,post_reserve=POST_WORK_RESERVE,summary={str(c):summary(rows,c) for c in (*CAPS,PRIMARY)},qa_current={k:v for k,v in qa.items() if not k.endswith('wall_ns')},qa_post={k:v for k,v in post.items() if not k.endswith('wall_ns')},rows=rows,production_admitted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for a in ('reference','policy','output'):p.add_argument('--'+a,required=True)
    a=p.parse_args();d=run(a.reference,a.policy);Path(a.output).write_text(json.dumps(d,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2))
