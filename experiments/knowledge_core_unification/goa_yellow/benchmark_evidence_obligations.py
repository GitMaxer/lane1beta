"""Prospective detached HKB evidence-obligation closure; no production writes."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import random

from .benchmark_proofs_hkb import load_core,OWNER,PIN,fixture
from .benchmark_source_support import BASE,view_for
from .evidence_obligations import evidence_obligations
from .extraction import GraphRequest,extract_view
from .proofs import Query
from .source_support import support_hkb

SCOPE='scope'
EXTERNAL={'head_observation','independent_head_source','premise_alternative','guard_alternative'}


def named(core):
    row=lambda a,p,b,s:(SCOPE,a,p,b,s)
    base=[row('a','p','b','body1'),row('b','q','c','body2')]
    h=lambda obj,s:row('a','h',obj,s)
    def make(name,rows,func=('p','q','h','g'),sources=(),guard=None,laws=None,pin=False):
        w=fixture(core,rows,functional=func)
        laws=laws or (core.Law('law',('p','q'),'h',guard=guard,sources=sources,
                               fit_versions=((SCOPE,w.scope_versions[SCOPE]),) if pin else ()),)
        return name,w,laws
    repeated=(core.Law('loop',('p','p','q'),'h',guard=('p','a'),sources=('training',)),)
    return [
        make('inferred_head',base),
        make('dependent_head',base+[h('c','body1')]),
        make('premise_repair_existing_head',base+[h('c','external')],sources=('body1',)),
        make('repair_then_head',base+[h('c','body1')],sources=('body1',)),
        make('guard_repair',base+[h('c','external'),row('a','g','yes','training')],sources=('training',),guard=('g','yes')),
        make('multiple_repairs',base+[h('c','external')],sources=('body1','body2')),
        make('alternative_minimal',[row('a','p','b','training'),row('b','q','c','training'),row('a','p','d','safe'),row('d','q','c','training'),h('c','external')],func=('q','h','g'),sources=('training',)),
        make('repeated_shape_guard_and_body',[row('a','p','a','training'),row('a','q','c','safe'),h('c','external')],laws=repeated),
        make('shared_repair_multi_values',[row('a','p','b','training'),row('b','q','c','safe'),row('b','q','d','safe2'),h('c','external'),h('d','external')],func=('p','g'),sources=('training',)),
        make('pin_revalidation',base,pin=True),
        make('stale_law',base,laws=(core.Law('law',('p','q'),'h',fit_versions=((SCOPE,'stale'),)),)),
        make('conflicting_premise',base+[row('a','p','d','other')]),
        make('competing_values_no_head',base+[row('a','u','d','other')],laws=(core.Law('law',('p','q'),'h'),core.Law('alt',('u',),'h'))),
        make('unknown_missing_path',base[:1]),
        make('inferred_blocked_body',base,sources=('body1','body2')),
    ]


def random_case(core,seed):
    rng=random.Random(seed);groups=('s0','s1','s2','s3','s4');rows=[]
    width=rng.randint(1,4)
    def add(a,p,b,s=None):rows.append((SCOPE,a,p,b,s or rng.choice(groups)))
    # Fixed finite typed role shape, independently randomized topology/source
    # combinations. All observations are synthetic test facts.
    for i,b in enumerate(('b','d','f','yes')[:width]):
        add('a','p',b)
        if rng.random()<.35:add('a','p',b)
        for c in rng.sample(('c','e','no'),rng.randint(1,3)):
            add(b,'q',c)
            if rng.random()<.3:add(b,'q',c)
    for c in ('c','e','no'):
        if rng.random()<.65:
            add('a','h',c)
            if rng.random()<.3:add('a','h',c)
    guarded=rng.random()<.4
    if guarded:
        add('a','g','yes')
        if rng.random()<.3:add('a','g','yes')
    func=('g',) # p/q/head are set-valued, not contradictory membership
    w=fixture(core,rows,functional=func)
    train=tuple(rng.sample(groups,rng.randint(0,len(groups))))
    law=core.Law('law',('p','q'),'h',guard=('g','yes') if guarded else None,sources=train,
                 fit_versions=((SCOPE,w.scope_versions[SCOPE]),) if rng.random()<.15 else ())
    return w,(law,)


def supported_value(native,obj):return any(t.expected==obj and t.status=='supported' for t in native.traces)


def external_test_revision(core,world,result,plan,*,omit=None,wrong_dependency=False,excluded_source=False):
    """Only a detached synthetic Map revision, never a GOA/HKB action.

    External fixture observations satisfy explicit source constraints unless
    an adversarial control deliberately violates one. Do not repair stale
    law pins; actual HKB must reject them until a real authority validates.
    """
    table={o.id:o for o in result.obligations};fulfilled={};add=[]
    for i,ident in enumerate(plan.obligations):
        o=table[ident]
        if o.kind not in EXTERNAL or ident==omit:continue
        assert o.object is not None and not o.write_permitted and not o.execution_permitted
        prohibited=set(o.source_exclusions)|{fulfilled[x] for x in o.exclude_sources_from if x in fulfilled}
        source=f'new-independent-group-{i}'
        while source in prohibited:source+='x'
        if wrong_dependency and o.exclude_sources_from:
            source=fulfilled[o.exclude_sources_from[0]]
        elif excluded_source and o.source_exclusions:
            source=o.source_exclusions[0]
        fulfilled[ident]=source
        key=f'external-test-observation-{i}'
        while key in world.records:key+='x'
        add.append(core.Fact(key,o.context,o.subject,o.predicate,o.object,source))
    return world.revise(add=tuple(add)),len(add)


def check_obligations(world,result,laws):
    ids={o.id for o in result.obligations};assert len(ids)==len(result.obligations)
    seen=set();values={v.object for v in result.support.values}
    for o in result.obligations:
        assert not o.write_permitted and not o.execution_permitted
        assert set(o.depends_on)<=seen and set(o.exclude_sources_from)<=set(o.depends_on)
        if o.kind in ('premise_alternative','guard_alternative'):
            assert o.current_receipts and o.object is not None
            for receipt in o.current_receipts:
                f=world.records[receipt.id]
                assert (f.scope,f.subject,f.role,f.obj,f.source)==(o.context,o.subject,o.predicate,o.object,receipt.source)
                assert f.source in o.source_exclusions
        if o.kind=='head_observation':
            assert o.object in values and not o.current_receipts
        if o.kind=='independent_head_source':
            assert o.object in values and o.current_receipts
        if o.kind in ('lookup_existing_slot','resolve_conflict','review_competing_proofs','law_revalidation','reacquire_current_view'):
            assert o.object is None
        seen.add(o.id)
    for p in result.plans:
        assert set(p.obligations)<=ids and p.minimum_in_examined_model
        assert p.external_observation_count==sum(next(o for o in result.obligations if o.id==i).kind in EXTERNAL for i in p.obligations)
        assert p.sufficient_under_current_law_declarations!=p.requires_law_revalidation


def brute_min_external_observations(world,laws,native,obj):
    """Independent actual-HKB trace oracle for per-value distinct repairs.

    Enumerate the HKB's own grounded traces, not GOA's repair DP. For each
    actual logical shape, inspect all matching current receipts to decide
    whether an allowed source already exists under training/head exclusions.
    Count unique shapes, including repeated guard/body occurrences.
    """
    head_groups={f.source for f in world.lookup(SCOPE,'a','h') if f.obj==obj}
    candidates=[]
    for t in native.traces:
        if t.expected!=obj:continue
        law=t.law;training=set(law.sources)
        shapes={(f.scope,f.subject,f.role,f.obj) for f in t.premises}
        exclusions=(training,*(training|{s} for s in sorted(head_groups-training)))
        for i,blocked in enumerate(exclusions):
            repairs=sum(not any(f.obj==target and f.source not in blocked
                                for f in world.lookup(scope,subject,role))
                        for scope,subject,role,target in shapes)
            candidates.append(repairs+int(i==0))
    return min(candidates) if candidates else None


def run(core):
    cases=named(core)+[(f'random-{i}',*random_case(core,101100+i)) for i in range(160)]
    counts=Counter();routes=Counter();kinds=Counter();failures=[];named_results={};control_results={};structures=set()
    for name,w,laws in cases:
        structures.add(tuple((f.subject,f.role,f.obj) for f in w.facts))
        v=view_for(w,laws)
        before=w.version
        native=core.read(w,laws,SCOPE,'a',budget=40000)
        if native.status=='deferred':counts['hkb_deferred']+=1;continue
        result=evidence_obligations(w,v,Query('a','h'),laws,owner=OWNER,
                                    verification_budget=BASE,extension_budget=BASE,budget=100000)
        assert w.version==before and not result.execution_permitted and not result.write_permitted
        assert result.work<=100000
        counts['worlds']+=1;counts['result_'+result.status]+=1
        check_obligations(w,result,laws)
        for o in result.obligations:kinds[o.kind]+=1
        if not name.startswith('random-'):
            named_results[name]={'result':result.status,'native':native.status,
                                 'plans':[(p.object,p.route,p.external_observation_count,p.requires_law_revalidation) for p in result.plans],
                                 'obligations':[o.kind for o in result.obligations]}
        for plan in result.plans:
            counts['plans']+=1;routes[plan.route]+=1
            independent_min=brute_min_external_observations(w,laws,native,plan.object)
            counts['independent_minimum_attempted']+=1
            if independent_min==plan.external_observation_count:counts['independent_minimum_confirmed']+=1
            else:failures.append((name,plan.object,'minimum_mismatch',independent_min,plan.external_observation_count))
            new,n=external_test_revision(core,w,result,plan)
            assert n==plan.external_observation_count and new.version!=before and w.version==before
            # Reanalyze the NEW current Map, not the old proof receipt.
            after=core.read(new,laws,SCOPE,'a',budget=40000)
            nv=view_for(new,laws)
            support=support_hkb(new,nv,Query('a','h'),laws,owner=OWNER,
                                verification_budget=BASE,extension_budget=BASE,budget=100000)
            if plan.requires_law_revalidation:
                counts['pin_revalidation_required']+=1
                if after.status=='stale_law' and support.status=='refused':counts['pin_revalidation_confirmed']+=1
                else:failures.append((name,plan.object,'expected_stale',after.status,support.status))
            else:
                counts['sufficiency_attempted']+=1
                got=supported_value(after,plan.object) and any(x.object==plan.object and x.status=='supported' for x in support.values)
                if got:counts['sufficiency_confirmed']+=1
                else:failures.append((name,plan.object,plan.route,after.status,support.status))
            if not name.startswith('random-'):
                named_results[name].setdefault('closure',[]).append((plan.object,after.status,support.status))
                # Explicit negative controls: wrong source and missing one
                # required observation. Some alternative actual proofs might
                # still support; retain observed behavior, do not claim all
                # omitted plans necessarily fail unless minimum proves it.
                wrong,_=external_test_revision(core,w,result,plan,excluded_source=True)
                bad=core.read(wrong,laws,SCOPE,'a',budget=40000)
                first=next((x for x in plan.obligations if next(o for o in result.obligations if o.id==x).kind in EXTERNAL),None)
                omitted,_=external_test_revision(core,w,result,plan,omit=first)
                partial=core.read(omitted,laws,SCOPE,'a',budget=40000)
                d={'wrong_source_supported':supported_value(bad,plan.object),'omitted_one_supported':supported_value(partial,plan.object),
                   'wrong_source_status':bad.status,'omitted_status':partial.status}
                if any(next(o for o in result.obligations if o.id==x).exclude_sources_from for x in plan.obligations):
                    wrong_dep,_=external_test_revision(core,w,result,plan,wrong_dependency=True)
                    q=core.read(wrong_dep,laws,SCOPE,'a',budget=40000)
                    d['wrong_dependency_supported']=supported_value(q,plan.object);d['wrong_dependency_status']=q.status
                control_results.setdefault(name,[]).append(d)
        if result.plans:
            # Fulfill the deduplicated union in topological order, independently
            # of the individual-plan revisions above. This tests that merging
            # exact obligations does not destroy any plan's source constraint.
            from types import SimpleNamespace
            union=SimpleNamespace(obligations=tuple(o.id for o in result.obligations))
            all_new,n=external_test_revision(core,w,result,union)
            counts['union_worlds_attempted']+=1
            counts['sum_individual_external_observations']+=sum(p.external_observation_count for p in result.plans)
            counts['deduplicated_union_external_observations']+=n
            after=core.read(all_new,laws,SCOPE,'a',budget=40000)
            if any(p.requires_law_revalidation for p in result.plans):
                counts['union_pin_revalidation']+=1
                if after.status!='stale_law':failures.append((name,'union_expected_stale',after.status))
            else:
                counts['union_sufficiency_values_attempted']+=len(result.plans)
                for p in result.plans:
                    if supported_value(after,p.object):counts['union_sufficiency_values_confirmed']+=1
                    else:failures.append((name,p.object,'union_sufficiency',after.status))
        if name=='shared_repair_multi_values':
            assert len(result.plans)==2 and len(result.obligations)==1
        if name=='repeated_shape_guard_and_body':
            assert result.plans[0].external_observation_count==1
            assert set(result.obligations[0].uses)=={'guard','premise'}
        if name=='alternative_minimal':assert result.plans[0].external_observation_count==1
        if name in ('conflicting_premise','competing_values_no_head','unknown_missing_path','stale_law'):
            assert not any(o.kind in EXTERNAL for o in result.obligations)
    # Truncated path/old view carry only lookup/reacquire obligations.
    _,w,laws=named(core)[0]
    partial=extract_view(w,GraphRequest(OWNER,w.version,SCOPE,('h','p','q'),depth=1,subjects=('a',)),BASE,owner=OWNER)
    r=evidence_obligations(w,partial,Query('a','h'),laws,owner=OWNER,
                           verification_budget=BASE,extension_budget=BASE,budget=4096)
    assert r.status=='unresolved' and all(o.kind=='lookup_existing_slot' and o.object is None for o in r.obligations)
    revised=w.revise(add=(core.Fact('external-simulation',SCOPE,'a','h','c','new'),))
    stale=evidence_obligations(revised,partial,Query('a','h'),laws,owner=OWNER,
                               verification_budget=BASE,extension_budget=BASE,budget=4096)
    assert stale.status=='revision_required' and stale.obligations[0].kind=='reacquire_current_view'
    # Exact logical boundary on a representative two-repair case.
    _,w,laws=next(x for x in named(core) if x[0]=='multiple_repairs');v=view_for(w,laws)
    exact=evidence_obligations(w,v,Query('a','h'),laws,owner=OWNER,
                                verification_budget=BASE,extension_budget=BASE,budget=100000)
    for cap in range(exact.work):
        r=evidence_obligations(w,v,Query('a','h'),laws,owner=OWNER,
                               verification_budget=BASE,extension_budget=BASE,budget=cap)
        assert r.work<=cap and not r.write_permitted
        assert not r.complete or r.status!='obligations'
    at=evidence_obligations(w,v,Query('a','h'),laws,owner=OWNER,
                            verification_budget=BASE,extension_budget=BASE,budget=exact.work)
    assert at==exact
    return {'hkb_blob_git_sha1':PIN,'worlds':dict(counts),'unique_structural_sets':len(structures),
            'routes':dict(routes),'obligation_kinds':dict(kinds),'named_cases':named_results,
            'negative_controls':control_results,'sufficiency_failures':failures,
            'truncated_lookup_only':True,'stale_reacquire_only':True,
            'budget_boundary':{'exact':exact.work,'every_lower_cap_no_complete_plan':exact.work},
            'scope':'synthetic facts on exact pinned external HKB; closure uses only detached test Map.revise with externally supplied synthetic observations; no GOA/HKB write, invented negative, or native authorization'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--hkb-core',required=True);ap.add_argument('--output');args=ap.parse_args()
    r=run(load_core(args.hkb_core));content=json.dumps(r,indent=2,sort_keys=True)+'\n'
    if args.output:Path(args.output).write_text(content)
    print(content,end='')
    if r['sufficiency_failures']:raise SystemExit(1)

if __name__=='__main__':main()
