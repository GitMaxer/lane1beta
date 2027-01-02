"""N27 independent exact GY17/HKB-U16 detached scope, verifier and source boundary."""
from dataclasses import replace
from types import SimpleNamespace,FunctionType
from pathlib import Path
from hashlib import sha256
import os
import sys
from types import CodeType
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.contract import decode,encode
from experiments.knowledge_core_unification.goa_orange_integration.role_refinement import refine_roles
from experiments.knowledge_core_unification.goa_orange_integration.role_refinement_batch import RoleBatchRequest
from experiments.knowledge_core_unification.goa_orange_yellow_logical_boundary.witness import (PINS,load_pinned,DetachedScopeSession,orange_fixture,world_partial_query,yellow_fixture)


@pytest.fixture(scope='module')
def pinned():
    hp=os.environ.get('G59_HKB_CORE');yp=os.environ.get('G59_YELLOW_SOURCE')
    if not hp or not yp:pytest.skip('independent exact GY17/U16 source not supplied')
    h,m,used=load_pinned(hp,yp)
    assert len(used)==30 and len(PINS['yellow_files'])==404
    assert sha256(Path(hp).read_bytes()).hexdigest()==PINS['hkb_core_sha256']
    assert used['logical_alternatives.py']==PINS['yellow_files']['logical_alternatives.py']
    # Independently compare actual executable code with freshly compiled
    # exact pinned bytes, not just imported module filename/source digest.
    for fn,path in ((m['logical_alternatives'].read_logical_alternatives,Path(yp)/'logical_alternatives.py'),(h.read,Path(hp))):
        compiled=compile(path.read_bytes(),str(path),'exec',dont_inherit=True,optimize=sys.flags.optimize)
        fresh=next(x for x in compiled.co_consts if type(x)is CodeType and x.co_name==fn.__name__)
        assert fresh==fn.__code__
    return h,m,hp,yp


def current(h,m,b,z,kind='same',pairs=None):
    w,bind,t,n=yellow_fixture(h,m,kind)
    if pairs is None:pairs=tuple((x.anchor,k)for x,k in zip(z[0].candidates,('a','b'),strict=True))
    return DetachedScopeSession(b,w,pairs,m['_verifier'],bind),w,bind,t,n,pairs


def flags(out):
    assert not out.source_identity_verified and not out.production_association_permitted and not out.execution_permitted


def test_exact_loader_pins_and_reject_wrong_input(pinned,tmp_path):
    h,m,hp,yp=pinned
    assert m['_verifier'].current()
    bad=tmp_path/'core.py';bad.write_bytes(Path(hp).read_bytes()+b'\n')
    with pytest.raises(ValueError,match='pinned HKB core changed'):load_pinned(bad,yp)
    missing=tmp_path/'yellow';missing.mkdir()
    with pytest.raises(ValueError,match='pinned Yellow source inventory changed'):load_pinned(hp,missing)
    assert m['_verifier'].current()


def test_independent_actual_scope_lazy_omission_conflict_ambiguity_and_revision(pinned,monkeypatch):
    h,m,_,_=pinned
    for seed in (23151,23153):
        b,z=orange_fixture(seed,n=2,mode='easy');raw=b.dumps();fixed=RoleBatchRequest(z,9,'fixed');lazy=RoleBatchRequest(z,9,'best_first')
        s,w,bind,t,n,pairs=current(h,m,b,z);wm=w.dump()
        full=s.evaluate(b,w,fixed,t,n);flags(full)
        assert full.status=='detached_conditional_agreement'and full.conditional_values==('x',)and full.orange_calls==9
        partial=s.evaluate(b,w,lazy,t,n);flags(partial)
        assert partial.status=='orange_current_scope_incomplete'and partial.orange_calls==7 and partial.orange_unread==2 and partial.yellow_status is None
        independent=m['logical_alternatives'].read_logical_alternatives(bind,w,t,n,budget=100000,policy='sequential')
        assert independent.status=='invariant_conditional_over_selected'
        for kind in ('conflict','unknown','distinct'):
            x,wx,_,tx,nx,_=current(h,m,b,z,kind)
            out=x.evaluate(b,wx,fixed,tx,nx);flags(out)
            assert out.status=='yellow_no_conditional_agreement'and not out.conditional_values
        for tx,nx,expected in ((t,replace(n,generation='foreign'),'yellow_scope_unqualified'),
                             (replace(t,navigation=replace(t.navigation,max_seeds=1)),n,'yellow_scope_unqualified'),
                             (t,replace(n,candidates=n.candidates[:1]),'explicit_selected_inventory_mismatch')):
            out=s.evaluate(b,w,fixed,tx,nx);flags(out);assert out.status==expected and not out.conditional_values
        # A complete ambiguous geometric inventory is sufficient, not a
        # geometric top-one assertion. Still no shared source identity.
        q,qz=world_partial_query(seed,n=2);p2=tuple((x.anchor,k)for x,k in zip(qz[0].candidates,('a','b'),strict=True))
        x=DetachedScopeSession(q,w,p2,m['_verifier'],bind);out=x.evaluate(q,w,RoleBatchRequest(qz,9,'fixed'),t,n)
        flags(out);assert out.status=='detached_conditional_agreement'and out.orange_status=='ambiguous_geometry'
        # Same-value change in current Orange source must re-read every
        # source; BoundaryResult is deliberately NOT a persistent proof.
        obs=next(data for op,data in decode(raw)['actions']if op=='write'and data['left']=='role0:q')
        b.write(encode(dict(obs,revision=1)),expected_prior=0)
        actual_reads=[];original_read=KnowledgeBody.read
        with monkeypatch.context()as scoped:
            def counted(owner,p,*a,**kw):actual_reads.append((owner,p));return original_read(owner,p,*a,**kw)
            scoped.setattr(KnowledgeBody,'read',counted)
            assert s.evaluate(b,w,fixed,t,n)==full
        assert len(actual_reads)==9 and all(owner is b for owner,_ in actual_reads)
        assert w.dump()==wm
        before=refine_roles(b,namespace=b._owner.namespace,blocks=z,budget=9,engine='prepared')
        loser=next(r for r in before.rows if r.unread);j=next(j for j,k in enumerate(z)if k.spec.key==loser.unread[0]);i=next(i for i,r in enumerate(z[j].candidates)if r.anchor==loser.anchor)
        b.revoke(b.read(z[j].candidates[i].packet).pins[0]);after=refine_roles(b,namespace=b._owner.namespace,blocks=z,budget=9,engine='prepared')
        assert before==after
        for req in (lazy,fixed):
            denied=s.evaluate(b,w,req,t,n);flags(denied)
            assert denied.status=='orange_current_scope_incomplete'and denied.yellow_status is None and not denied.conditional_values
        assert s.evaluate(b,w,fixed,t,n).orange_status=='partial_scope'


def test_clone_aba_wrong_enumeration_and_pure_same_set_permutation(pinned,monkeypatch):
    h,m,_,_=pinned;b,z=orange_fixture(23157,n=2,mode='easy');s,w,bind,t,n,pairs=current(h,m,b,z);fixed=RoleBatchRequest(z,9,'fixed');raw=b.dumps()
    full=s.evaluate(b,w,fixed,t,n);assert full.status=='detached_conditional_agreement'
    # Permuting the caller pairing does not affect a constant conditional
    # value over exactly the same selected SET; not a verified bijection.
    swapped=((pairs[0][0],pairs[1][1]),(pairs[1][0],pairs[0][1]))
    x=DetachedScopeSession(b,w,swapped,m['_verifier'],bind);assert x.evaluate(b,w,fixed,t,n)==full
    flags(full)
    wrong=DetachedScopeSession(b,w,((pairs[0][0],'a'),(pairs[1][0],'other')),m['_verifier'],bind)
    denied=wrong.evaluate(b,w,fixed,t,n);assert denied.status=='explicit_selected_inventory_mismatch';flags(denied)
    with pytest.raises(ValueError):DetachedScopeSession(b,w,(pairs[0],pairs[0]),m['_verifier'],bind)
    wrong_anchor=DetachedScopeSession(b,w,((pairs[0][0],'a'),('wrong-anchor','b')),m['_verifier'],bind)
    clone=h.Map.load(w.dump());row=next(iter(w.records.values()));mut=w.revise(retract=(row.key,),add=(replace(row,source='other'),));aba=mut.revise(retract=(row.key,),add=(row,))
    assert clone.version==aba.version==w.version and clone is not w and aba is not w
    orange_clone=KnowledgeBody.loads(raw)
    original=KnowledgeBody.read;reads=[]
    def counted(self,p,*a,**kw):reads.append(p);return original(self,p,*a,**kw)
    monkeypatch.setattr(KnowledgeBody,'read',counted)
    for bo,wo in ((b,clone),(b,aba),(b,mut),(orange_clone,w)):
        out=s.evaluate(bo,wo,fixed,t,n);assert out.status=='foreign_or_new_owner_snapshot'and out.orange_calls==0;flags(out)
    out=wrong_anchor.evaluate(b,w,fixed,t,n);assert out.status=='explicit_orange_inventory_mismatch'and out.orange_calls==0;flags(out)
    assert not reads and b.dumps()==raw


def test_original_arbitrary_api_and_unpinned_binding_refused_before_reads(pinned,monkeypatch):
    h,m,_,_=pinned;b,z=orange_fixture(23161,n=2,mode='easy');s,w,bind,t,n,pairs=current(h,m,b,z,'conflict');fixed=RoleBatchRequest(z,9,'fixed')
    actual=s.evaluate(b,w,fixed,t,n);assert actual.status=='yellow_no_conditional_agreement'
    # Original 57d2e7fb accepted this plain public API argument and emitted
    # 'forged' as detached agreement, despite actual conflict. No mutations
    # of interpreter internals required. New capability must reject it.
    fake=SimpleNamespace(read_logical_alternatives=lambda *a,**k:SimpleNamespace(identity_verified=False,execution_permitted=False,write_permitted=False,alternatives=(SimpleNamespace(subject='a'),SimpleNamespace(subject='b')),selected_batch_complete=True,every_candidate_qualified=True,status='invariant_conditional_over_selected',work=0,invariant_conditional_values=('forged',)))
    def forbidden(*a,**kw):raise AssertionError('invalid external verifier before Orange read')
    monkeypatch.setattr(KnowledgeBody,'read',forbidden)
    with pytest.raises(ValueError):DetachedScopeSession(b,w,pairs,fake,bind)
    with pytest.raises(TypeError):s.evaluate(b,w,fixed,fake,bind,t,n)
    original=m['logical_alternatives'].read_logical_alternatives
    monkeypatch.setattr(m['logical_alternatives'],'read_logical_alternatives',fake.read_logical_alternatives)
    out=s.evaluate(b,w,fixed,t,n);assert out.status=='yellow_verifier_contract_failure'and out.orange_calls==0 and not out.conditional_values;flags(out)
    monkeypatch.setattr(m['logical_alternatives'],'read_logical_alternatives',original)
    code=original.__code__
    monkeypatch.setattr(original,'__code__',fake.read_logical_alternatives.__code__)
    out=s.evaluate(b,w,fixed,t,n);assert out.status=='yellow_verifier_contract_failure'and out.orange_calls==0
    monkeypatch.setattr(original,'__code__',code)
    out=s.evaluate(b,w,fixed,SimpleNamespace(),n);assert out.status=='yellow_verifier_contract_failure'and out.orange_calls==0
    # Public frozen binding dataclass can be replaced; exact type alone
    # cannot prove bind_hkb_read actually validated this function.
    def unapproved(*a,**kw):raise AssertionError('unapproved HKB read reached')
    fake_read=FunctionType(unapproved.__code__,h.read.__globals__,name='read')
    bad=replace(bind,read_fn=fake_read,code_pins=(fake_read.__code__,*bind.code_pins[1:]))
    assert m['hkb_direct']._binding_current(bad) # caller-authored code pins alone are not enough.
    with pytest.raises(ValueError):DetachedScopeSession(b,w,pairs,m['_verifier'],bad)
    with pytest.raises(ValueError):DetachedScopeSession(b,w,pairs,m['_verifier'],replace(bind))
    # Even a fresh legitimate bind is not the exact capability-owned binding.
    independently_bound=m['hkb_direct'].bind_hkb_read(h.read)
    with pytest.raises(ValueError):DetachedScopeSession(b,w,pairs,m['_verifier'],independently_bound)
    orig_hkb_code=h.read.__code__;monkeypatch.setattr(h.read,'__code__',fake_read.__code__)
    out=s.evaluate(b,w,fixed,t,n);assert out.status=='yellow_verifier_contract_failure'and out.orange_calls==0
    monkeypatch.setattr(h.read,'__code__',orig_hkb_code)
    # Re-loading exact external bytes creates a distinct capability; old
    # isolated module cannot be used after replacement in sys.modules.
    _,m2,_=load_pinned(pinned[2],pinned[3]);assert m2['_verifier'].current()and not m['_verifier'].current()
    out=s.evaluate(b,w,fixed,t,n);assert out.status=='yellow_verifier_contract_failure'and out.orange_calls==0
