"""Finite current-law panel support is not native/empirical authority.

The same declared law is supported on independent held actual HKB rows,
and the law-fit audit returns genuine positive finite diagnostic evidence.
No producer of learned-rule issuance or acquired source exists in this
detached fixture. Never convert a truthy audit object into authorization.
"""
from pathlib import Path
import os
import pytest
from .benchmark_proofs_hkb import load_core
from .test_law_fit_audit import make,audit
from .cognitive_menu import RelationIntent,dispatch
from .proofs import Query
from .cognitive_handoff import preflight_cognitive
from .test_stock_role_transport import LocalOwner
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,Layout

def test_current_finite_fit_audit_and_held_support_never_qualify_law_object():
    source=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not source or not Path(source).is_file():pytest.skip('external pinned actual HKB required')
    h=load_core(source)
    w,law,manifest,selection=make(h)
    # Separate held source groups and vocabulary, unchanged fit shards/pins.
    types=dict(w.entities)|{'S':'T','A':'T','B':'T'}
    held=(h.Fact('held/x','held','S','p','A','held/body1'),
          h.Fact('held/y','held','A','q','B','held/body2'),
          h.Fact('held/g','held','S','g','yes','held/guard'),
          h.Fact('held/h','held','S','h','B','held/head'))
    w=h.Map(types,w.roles,w.facts+held)
    outcome=audit(h,w,law,manifest,selection)
    assert outcome.status=='finite_panel_consistent' and outcome.finite_support_verified
    assert outcome.generation==w.version and outcome.fit_versions==law.fit_versions
    assert not outcome.learner_origin_verified and not outcome.empirical_law_authority
    oracle=h.read(w,(law,),'held','S')
    assert oracle.status=='supported' and oracle.values==('B',)
    i=RelationIntent('owner',w.version,'held',Query('S','h'),(law,),True,'support_masked')
    r=dispatch(w,i,budget=4096)
    assert r.status=='conditional_supported'
    owner=LocalOwner(1);bank=NativeKnowledgeCore(1,Layout(),capacity=1)
    before=bank.fingerprint();calls=[]
    def owner_fixture(*args):return True  # detached fixture, no real production association
    def qualify(*args):
        calls.append(args)
        return outcome
    opts=dict(source_pin='a'*64,cue64=(1.,)+(0.,)*63,uncertainty=.1,
              verification_budget=8192,native_owner=owner,native_bank=bank,qualify_owner=owner_fixture)
    # The actual dataclass object is truthy but never literal True.
    assert bool(outcome)
    with pytest.raises(ValueError,match='law qualification'):
        preflight_cognitive(w,i,r,qualify_law=qualify,**opts)
    assert len(calls)==1 and calls[0][0] is w and calls[0][1]==law
    with pytest.raises(ValueError,match='law qualification'):
        preflight_cognitive(w,i,r,qualify_law=lambda *_:outcome.empirical_law_authority,**opts)
    assert bank.fingerprint()==before and bank.pages==()
