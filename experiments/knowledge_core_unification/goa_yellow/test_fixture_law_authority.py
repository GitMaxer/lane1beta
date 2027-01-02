"""Actual externally authored U16 fixture issuer lifecycle; no prod authority."""
import os,sys
from pathlib import Path
from dataclasses import replace
import pytest
from .benchmark_u16_recurrent_transfer import load_reference
from .u16_fixture_issuer import ExternalFixtureIssuer
from .fixture_law_verify import verify_fixture_law
from .hkb_direct import bind_hkb_read
from .law_fit_audit import FitBudget
@pytest.fixture(scope='module')
def ext():
    root=os.environ.get('GOA_U16_EXTERNAL_REFERENCE');manifest=os.environ.get('GOA_U16_EXTERNAL_MANIFEST')
    if not root or not manifest or not Path(manifest).is_file():pytest.skip('external pinned author U16 fixtures required')
    core,_,bench,_,_=load_reference(root,manifest);geo=sys.modules['hkb.geometry'];worlds=sys.modules['experiments.worlds'];split=worlds.generate(1000,1701)
    return core,geo,bench,worlds,root,manifest,split
def issue(ext,label='fixture-test'):
    core,geo,bench,worlds,root,m,split=ext;i=ExternalFixtureIssuer(core,geo,bench,worlds,root,m,label)
    token=i.preissue(split,1701);receipts,selected=i.execute(token,split)
    return i,token,receipts,selected
def verify(ext,issuer,receipt,selection,law=None,w=None,scope=None,subject=None,cap=1000000):
    core,_,_,_,_,_,split=ext;b=bind_hkb_read(core.read)
    return verify_fixture_law(b,split.visible if w is None else w,issuer.registry,receipt,selection,selection.law if law is None else law,total_work_units=cap,fit_budget=FitBudget(max_work_units=1000000,max_scope_rows=65536),query_scope=scope,query_subject=subject)
def test_actual_author_issuance_and_current_support(ext):
    i,t,rs,ss=issue(ext);split=ext[-1]
    for r,s in zip(rs,ss):
        x=verify(ext,i,r,s);assert x.status=='fixture_current_verified',(x.status,x.reason)
        assert x.active_original_issuance_verified and x.finite_support_verified and x.actual_fit_witness_match and x.captured_ranking_origin_verified and not x.production_authority and not x.empirical_law_authority and not x.independent_ranking_scores_verified
        m=i.registry.lookup(r.issue_id).manifest
        fit_subject=next(a for a in m.training.names if split.visible.lookup(m.training.scope,a,s.law.guard[0])[0].obj==s.law.guard[1])
        q=verify(ext,i,r,s,scope=m.training.scope,subject=fit_subject);assert q.status=='fixture_current_verified' and q.query_status=='dependent_match' and not q.query_hkb_supported
        h=next(f for f in split.hidden if split.visible.lookup(f.scope,f.subject,s.law.guard[0])[0].obj==s.law.guard[1])
        q=verify(ext,i,r,s,scope=h.scope,subject=h.subject);assert q.query_status=='inferred' and not q.query_hkb_supported
        full=split.visible.revise(add=split.hidden);q=verify(ext,i,r,s,w=full,scope=h.scope,subject=h.subject);assert q.query_status=='supported' and q.query_hkb_supported and not q.production_authority
def test_token_one_shot_copies_and_original_identity(ext):
    i,t,rs,ss=issue(ext);split=ext[-1]
    with pytest.raises(ValueError):i.execute(t,split)
    with pytest.raises(ValueError):i.execute(replace(t),split)
    r,s=rs[0],ss[0]
    for receipt,selection,law in ((replace(r),s,s.law),(r,replace(s),s.law),(r,s,replace(s.law)),(r,replace(s,ranking=tuple((v*.9,p) for v,p in s.ranking)),s.law),(r,s,replace(s.law,path=s.law.path[::-1]))):
        x=verify(ext,i,receipt,selection,law=law);assert x.status=='refused' and not x.active_original_issuance_verified
    # Mutating a frozen object with unsafe reflective access does not bypass
    # immutable captured content digest, even with exact original identity.
    orig=s.ranking
    try:
        object.__setattr__(s,'ranking',tuple((v*.9,p) for v,p in orig));assert verify(ext,i,r,s).reason=='original_external_content_changed'
    finally:object.__setattr__(s,'ranking',orig)
def test_changed_scope_source_repins_and_ABA_revocation(ext):
    i,t,rs,ss=issue(ext);r,s=rs[0],ss[0];split=ext[-1];w=split.visible
    row=w.records[t.manifests[0].training.fact_ids[0]]
    nw=w.revise(retract=(row.key,),add=(replace(row,source='new-group'),))
    x=verify(ext,i,r,s,w=nw);assert x.status=='refused' and x.reason=='original_fit_scope_stale'
    forgedlaw=replace(s.law,fit_versions=tuple((scope,nw.scope_versions[scope]) for scope,_ in s.law.fit_versions))
    x=verify(ext,i,r,replace(s,law=forgedlaw),law=forgedlaw,w=nw);assert x.status=='refused'
    restored=nw.revise(retract=(row.key,),add=(row,));assert restored.version==w.version and restored is not w
    assert verify(ext,i,r,s,w=restored).status=='fixture_current_verified'
    i.revoke(r);x=verify(ext,i,r,s,w=restored);assert x.status=='refused' and not x.active_original_issuance_verified
def test_same_digest_foreign_issuer_and_preissue_config(ext):
    # Same fixture label and configuration deliberately yield equal public
    # receipt bytes, but independent external registry capabilities/identity.
    a,t,rs,ss=issue(ext,'same-label');b,t2,rs2,ss2=issue(ext,'same-label')
    assert rs[0]==rs2[0] and ss[0]==ss2[0] and rs[0] is not rs2[0]
    assert verify(ext,b,rs[0],ss[0]).status=='refused'
    assert verify(ext,a,rs2[0],ss2[0]).status=='refused'
    assert verify(ext,b,rs2[0],ss2[0]).status=='fixture_current_verified'
    core,geo,bench,worlds,root,m,split=ext;c=ExternalFixtureIssuer(core,geo,bench,worlds,root,m,'config')
    token=c.preissue(split,1701)
    with pytest.raises(ValueError):c.execute(replace(token),split)
    changed=replace(split,visible=split.visible.revise(add=split.hidden))
    with pytest.raises(ValueError):c.execute(token,changed)
    receipts,selected=c.execute(token,split);assert verify(ext,c,receipts[0],selected[0]).status=='fixture_current_verified'
def test_visible_budget_never_forges_qualification(ext):
    i,t,rs,ss=issue(ext);r,s=rs[0],ss[0];a=verify(ext,i,r,s)
    assert a.status=='fixture_current_verified'
    for cap in (0,1,100,1000,a.work-1):
        x=verify(ext,i,r,s,cap=cap);assert x.status!='fixture_current_verified' and x.work<=cap and not x.production_authority
    assert verify(ext,i,r,s,cap=a.work).status=='fixture_current_verified'

def test_revoked_during_current_requalification(ext):
    from unittest.mock import patch
    from .u16_fixture_issuer import FixtureRegistry
    i,t,rs,ss=issue(ext);r,s=rs[0],ss[0];original=FixtureRegistry.lookup;calls=[]
    def lookup(view,key):
        calls.append(key)
        if len(calls)==2:i.revoke(r)
        return original(view,key)
    with patch.object(FixtureRegistry,'lookup',lookup):
        x=verify(ext,i,r,s)
    assert x.status=='refused' and x.reason=='external_issuance_no_longer_active' and not x.active_original_issuance_verified and not x.query_values

def test_tampered_capture_and_learner_code_refused(ext):
    from unittest.mock import patch
    i,t,rs,ss=issue(ext);r,s=rs[0],ss[0];entry=i.registry.lookup(r.issue_id)
    original=entry.evidence
    try:
        object.__setattr__(entry,'evidence',original[:-1])
        x=verify(ext,i,r,s);assert x.status=='refused' and x.reason=='original_fit_transcript_content_changed'
    finally:object.__setattr__(entry,'evidence',original)
    old=t.seed
    try:
        object.__setattr__(t,'seed',old+1)
        x=verify(ext,i,r,s);assert x.status=='refused' and x.reason=='original_preissue_token_content_changed'
    finally:object.__setattr__(t,'seed',old)
    core,geo,bench,worlds,root,m,split=ext;c=ExternalFixtureIssuer(core,geo,bench,worlds,root,m,'pinned-code')
    token=c.preissue(split,1701)
    with patch.object(bench,'discover',lambda *a,**kw:s):
        with pytest.raises(ValueError):c.execute(token,split)
    # No actual learner invocation after the code check was accepted.
    r2,s2=c.execute(token,split);assert verify(ext,c,r2[0],s2[0]).status=='fixture_current_verified'

def test_actual_author_refusal_never_commits_partial_issuance(ext):
    core,geo,bench,worlds,root,m,split=ext
    scopes=tuple(split.vocab)[:2];a=next(f for f in split.visible.facts if f.scope==scopes[0]);f=next(f for f in split.visible.facts if f.scope==scopes[1])
    bad=replace(split,visible=split.visible.revise(retract=(f.key,),add=(replace(f,source=a.source),)))
    c=ExternalFixtureIssuer(core,geo,bench,worlds,root,m,'author-veto');token=c.preissue(bad,1701)
    with pytest.raises(ValueError,match='overlapping source panels'):c.execute(token,bad)
    assert not c._issues
    with pytest.raises(ValueError,match='unissued_or_consumed_token'):c.execute(token,bad)
