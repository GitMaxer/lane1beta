"""Exact current scenario quotient without source-evidence identity merging."""
from dataclasses import replace
import pytest
from .test_multi_root_regular import hc
from .benchmark_recursive_reasoning import FULL,S,fixture
from .proofs import Query
from .law_catalog import caller_catalog_pin
from .test_multi_root_source_sensitivity import oracle,sem
from .multi_root_source_sensitivity import certified_multi_root_source_sensitivity,verify_multi_root_source_sensitivity,selected_source_witness
OWNER='source-quotient'

def solve(b,w,qs,laws,labels,mode='quotient',cap=1000000,policy='observations_only'):
    p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);r=certified_multi_root_source_sensitivity(b,w,p,qs,laws,labels=labels,policy=policy,method='reverse',total_work_units=cap,budget=FULL,verification_mode=mode);return r,p

def test_equivalent_labels_distinct_actual_selected_receipts(hc):
    h,b=hc;w,q,laws=fixture(h,5,[(0,1)],direction='right',seed=False,extra=(('x0','edge','x1','backup'),('x1','reach','x4','e0'),('x1','reach','x4','backup')));qs=(q,Query('x1','reach'));labels=('e0','backup','absent')
    a,p=solve(b,w,qs,laws,labels);plain,_=solve(b,w,qs,laws,labels,'plain');assert a.complete,a.reason;assert a.result==plain.result and a.quotient_stats.classes==1 and a.quotient_stats.labels==3
    for label in labels:
        witness=selected_source_witness(a.result,qs[0],'x4',label,total_work_units=10000);assert witness.complete
        for g in witness.steps:
            if g.observed:assert g.observed.source!=label
            for hop in (*g.hops,*((g.guard,) if g.guard else ())):assert hop.receipts[0].source!=label
    # Same logical scenario class is not a license to transfer actual source
    # witness for excluded label 'e0' into scenario 'e0'.
    r=a.result;groups=list(r.groups);g=next(g for g in groups if g.observed is not None and g.observed.source=='backup');other=next(x for x in groups if x.state==g.state and x.object==g.object and x.observed is not None and x.observed.source=='e0');i=groups.index(g);groups[i]=replace(g,observed=other.observed)
    forged=replace(r,groups=tuple(groups));assert not verify_multi_root_source_sensitivity(b,w,p,qs,laws,forged,labels=labels,policy=r.policy,total_work_units=100000,budget=FULL,verification_mode='quotient').ok

def test_direct_status_separation_and_declared_policy(hc):
    h,b=hc;w,q,laws=fixture(h,5,[(0,1)],direction='right',seed=False,extra=(('x0','reach','x4','direct'),('x1','reach','x4','body'),('x0','edge','x1','backup'),('x1','reach','x4','second-body')));qs=(q,);labels=('direct','body','second-body','backup','e0','absent')
    a,p=solve(b,w,qs,laws,labels);assert a.complete and a.quotient_stats.classes>=2;assert sem(a.result)==oracle(h,w,qs,laws,labels,'observations_only')
    v=a.result.outcomes[0].values[0];assert v.observed&1==0 and v.conditional&1
    laws=tuple(replace(l,sources=('body',)) if l.key=='advance' else l for l in laws);a,p=solve(b,w,qs,laws,labels,policy='observations_and_declared_law_sources');assert a.complete and a.quotient_stats.classes>=2;assert sem(a.result)==oracle(h,w,qs,laws,labels,'observations_and_declared_law_sources')

def test_actual_conflict_stale_shape_and_exact_cap(hc):
    h,b=hc;w,q,laws=fixture(h,6,[(0,1),(1,2)],direction='right',seed=False,guarded=True,guards=((0,'yes'),(1,'yes')),extra=(('x2','reach','x5','actual'),));qs=(q,Query('x3','reach'));labels=('actual','gsrc','e0','e1','absent','contrary');a,p=solve(b,w,qs,laws,labels);assert a.complete
    for cap in (0,1,16,a.work//2,a.work-1):
        x,_=solve(b,w,qs,laws,labels,cap=cap);assert not x.complete and x.result is None and x.work<=cap and x.quotient_stats is None
    assert solve(b,w,qs,laws,labels,cap=a.work)[0].complete
    n=w.revise(add=(h.Fact('clash',S,'x1','g','no','contrary'),));x,_=solve(b,n,qs,laws,labels);assert not x.complete and 'conflict' in x.reason
    assert not verify_multi_root_source_sensitivity(b,n,p,qs,laws,a.result,labels=labels,policy=a.result.policy,total_work_units=100000,budget=FULL,verification_mode='quotient').ok
    with pytest.raises(ValueError):solve(b,w,qs,laws,labels,mode='auto')

def test_conservative_gated_word_width_decline_and_reduction(hc):
    h,b=hc;w,q,laws=fixture(h,6,[(0,1)],direction='right',seed=False,extra=(('x0','edge','x1','backup'),('x1','reach','x5','e0'),('x1','reach','x5','backup')));qs=(q,Query('x1','reach'));labels=('e0','backup','absent')
    plain,p=solve(b,w,qs,laws,labels,'plain');g,_=solve(b,w,qs,laws,labels,'quotient_gated');assert plain.complete and g.complete and plain.result==g.result
    assert not g.quotient_stats.applied and not g.quotient_stats.partition_complete and g.quotient_stats.classes is None and g.quotient_stats.grouping_work==1 and g.work==plain.work+1
    # Enough actual original scenario bits to reduce root×class words when
    # all labels are semantically equivalent, without merging receipts.
    labels=tuple(['e0','backup']+[f'absent{i}' for i in range(40)]);g,_=solve(b,w,qs,laws,labels,'quotient_gated');assert g.complete and g.quotient_stats.applied and g.quotient_stats.partition_complete and g.quotient_stats.classes==1
    assert sem(g.result)==oracle(h,w,qs,laws,labels,'observations_only')
    # Distinct actual root observations induce many distinct direct-status
    # effects, enough to prove no possible word reduction from partial split.
    n=48;w,q,laws=fixture(h,n,(),direction='right',seed=False,extra=tuple((f'x0','reach',f'x{i}',f's{i}') for i in range(n)));qs=(q,Query('x1','reach'));labels=tuple(f's{i}' for i in range(n));g,_=solve(b,w,qs,laws,labels,'quotient_gated');assert g.complete and not g.quotient_stats.applied and not g.quotient_stats.partition_complete and g.quotient_stats.lower_bound_classes>32 and g.quotient_stats.classes is None
    assert sem(g.result)==oracle(h,w,qs,laws,labels,'observations_only')
