import os
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
import pytest
from .benchmark_proofs_hkb import load_core
from .hkb_direct import bind_hkb_read
from .law_fit_audit import FitPanel,FitManifest,FitBudget,check_fit_metadata,audit_path_fit
@pytest.fixture(scope='module')
def core():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p or not Path(p).is_file():pytest.skip('external pinned actual HKB core required')
    return load_core(p)
def make(core):
    scopes=('fit','review');types={'yes':'T','no':'T','other':'T'};rows=[]
    for s in scopes:
        names=[s+str(i) for i in range(3)];types.update({x:'T' for x in names})
        p=(1,0,2);q=(0,2,1)
        for i,x in enumerate(names):
            rows.extend(((s,x,'p',names[p[i]],s+'/body'),(s,x,'q',names[q[i]],s+'/body'),(s,x,'g','yes',s+'/guard'),(s,x,'h',names[q[p[i]]],s+'/head')))
        # Source from an actual observation outside chart names is still in
        # author's whole-scope source inventory and must not disappear.
        rows.append((s,'other','g','no',s+'/outside'))
    roles=tuple(core.Role(p,'T','T',True) for p in ('p','q','g','h'))
    w=core.Map(types,roles,tuple(core.Fact(f'f{i:03d}',s,a,p,v,g) for i,(s,a,p,v,g) in enumerate(rows)))
    panels=tuple(FitPanel(s,tuple(s+str(i) for i in range(3)),tuple(r.key for r in w.facts if r.scope==s)) for s in scopes)
    f=FitManifest(*panels,('p','q'),'h',('g','yes'),min_rows=1)
    l=core.Law('h/g/yes',('p','q'),'h',('g','yes'),tuple(sorted({r.source for r in w.facts})),tuple((s,w.scope_versions[s]) for s in scopes))
    ranking=((1.,('p','q')),(.9,('q','p')),(.8,('p','p')),(.7,('q','q')))
    selection=SimpleNamespace(law=l,status='selected',ranking=ranking,support=3,checked=3)
    return w,l,f,selection
def audit(core,w,l,m,s=None,cap=1000000):
    b=bind_hkb_read(core.read);return audit_path_fit(b,w,l,m,selection=s,budget=FitBudget(max_work_units=cap))
def test_exact_scope_census_and_finite_support_not_authority(core):
    w,l,m,s=make(core);r=audit(core,w,l,m,s)
    assert r.status=='finite_panel_consistent' and r.scope_census_verified and r.panel_eligibility_verified and r.finite_support_verified and r.ranking_shape_verified
    assert (r.training_examples,r.validation_examples,r.checked_training,r.checked_validation,r.trace_count)==(3,3,3,3,6)
    assert 'fit/outside' in r.source_groups and not r.learner_origin_verified and not r.ranking_scores_verified and not r.empirical_law_authority
    # Public author-shaped Selection with invented numeric scores and same
    # shape is indistinguishable to finite panel support checker.
    forged=SimpleNamespace(**(vars(s)|{'ranking':tuple((v*.9,path) for v,path in s.ranking)}))
    x=audit(core,w,l,m,forged);assert x.finite_support_verified and x.ranking_shape_verified and not x.learner_origin_verified
    # Actual bound sources cannot count fit observations as new independent
    # support, even though the historical unbound fit was consistent.
    assert core.read(w,(l,),'fit','fit0').status=='dependent_match'
    md=check_fit_metadata(bind_hkb_read(core.read),w,l);assert md.current_fit and not md.empirical_law_authority
def test_manifest_omission_and_forged_path_source(core):
    w,l,m,s=make(core)
    bad=replace(m,training=replace(m.training,fact_ids=m.training.fact_ids[:-1]));r=audit(core,w,l,bad,s);assert not r.scope_census_verified and r.reason=='incomplete_or_foreign_scope_census'
    badlaw=replace(l,sources=l.sources[1:]);r=audit(core,w,badlaw,m);assert r.current_fit and r.scope_census_verified and not r.finite_support_verified and r.reason=='declared_source_inventory_mismatch'
    badlaw=replace(l,path=('q','p'));r=audit(core,w,badlaw,m);assert r.current_fit and r.panel_eligibility_verified and not r.finite_support_verified and r.reason=='fit_path_disagrees_with_observed_head'
def test_current_fit_revision_repinned_forgery_and_unrelated_aba(core):
    w,l,m,s=make(core);r=audit(core,w,l,m,s);assert r.finite_support_verified
    row=next(x for x in w.facts if x.scope=='fit' and x.role=='h')
    nw=w.revise(retract=(row.key,),add=(replace(row,source='fit/body'),))
    assert not audit(core,nw,l,m,s).current_fit
    badlaw=replace(l,fit_versions=tuple((sc,nw.scope_versions[sc]) for sc,_ in l.fit_versions),sources=tuple(sorted({r.source for r in nw.facts})))
    r=audit(core,nw,badlaw,m);assert r.current_fit and r.scope_census_verified and not r.finite_support_verified and r.reason=='fit_source_dependent_trace'
    # Same-value independent new source changes fit hash; original law stale,
    # explicit repinned metadata still cannot authenticate learner origin.
    nw=w.revise(add=(replace(row,key='new-head',source='fit/new_independent'),));assert not audit(core,nw,l,m,s).current_fit
    m2=replace(m,training=replace(m.training,fact_ids=tuple(sorted((*m.training.fact_ids,'new-head')))))
    l2=replace(l,fit_versions=tuple((sc,nw.scope_versions[sc]) for sc,_ in l.fit_versions),sources=tuple(sorted({r.source for r in nw.facts})))
    r=audit(core,nw,l2,m2);assert r.finite_support_verified and not r.learner_origin_verified
    unrelated=w.revise(add=(core.Fact('other-scope','held','other','g','no','held-source'),))
    r=audit(core,unrelated,l,m,s);assert r.finite_support_verified and r.generation!=w.version
    aba=nw.revise(retract=('new-head',));assert aba.version==w.version and audit(core,aba,l,m,s).finite_support_verified
def test_budget_exact_and_selection_shape(core):
    w,l,m,s=make(core);a=audit(core,w,l,m,s);assert a.finite_support_verified
    for cap in range(a.work):
        r=audit(core,w,l,m,s,cap);assert not r.finite_support_verified and r.work<=cap
    assert audit(core,w,l,m,s,a.work).finite_support_verified
    fake=SimpleNamespace(**(vars(s)|{'support':2}));r=audit(core,w,l,m,fake);assert not r.finite_support_verified and not r.ranking_shape_verified

def test_same_scope_digest_different_untrusted_panel_manifests(core):
    """Complete scope hash does not authenticate the original chart names."""
    w,l,m,s=make(core);types=dict(w.entities);rows=list(w.facts)
    # A second closed chart component in each *same* fit scope with
    # contrary head observations. A caller can cherry-pick the original
    # supported component while still supplying every actual scope row.
    for scope in ('fit','review'):
        names=tuple(scope+'bad'+str(i) for i in range(3));types.update({a:'T' for a in names})
        p=(1,0,2);q=(0,2,1)
        for i,a in enumerate(names):
            correct=q[p[i]];wrong=(correct+1)%3
            for pred,obj,src in (('p',names[p[i]],scope+'/body'),('q',names[q[i]],scope+'/body'),('g','yes',scope+'/guard'),('h',names[wrong],scope+'/head')):
                rows.append(core.Fact(f'{scope}-bad-{i}-{pred}',scope,a,pred,obj,src))
    nw=core.Map(types,w.roles,tuple(rows))
    l2=replace(l,fit_versions=tuple((sc,nw.scope_versions[sc]) for sc,_ in l.fit_versions))
    panels=tuple(replace(p,fact_ids=tuple(r.key for r in nw.facts if r.scope==p.scope)) for p in (m.training,m.validation))
    subset=replace(m,training=panels[0],validation=panels[1])
    s2=SimpleNamespace(**(vars(s)|{'law':l2}))
    x=audit(core,nw,l2,subset,s2);assert x.finite_support_verified and x.scope_census_verified and not x.learner_origin_verified
    full=replace(subset,training=replace(panels[0],names=tuple(sorted((*panels[0].names,*[f'fitbad{i}' for i in range(3)])))),validation=replace(panels[1],names=tuple(sorted((*panels[1].names,*[f'reviewbad{i}' for i in range(3)])))))
    y=audit(core,nw,l2,full,SimpleNamespace(**(vars(s2)|{'support':6,'checked':6})))
    assert not y.finite_support_verified and y.scope_census_verified and y.reason=='fit_path_disagrees_with_observed_head'
    assert x.law_digest==y.law_digest and x.fit_versions==y.fit_versions
