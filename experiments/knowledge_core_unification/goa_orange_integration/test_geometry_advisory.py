from dataclasses import replace
from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode
from ..goa_orange_integration_review.test_current_geometry_batch_pool_review import fixture
from .current_geometry_batch import PhasePairPlan,MultiScopePhasePlan
from .multi_scope_phase_expression import ScopedPhaseAtom
from .geometry_advisory import issue_geometry_advisory,verify_geometry_advisory,full_batch_numeric_json

def test_advisory_four_plans_current_roles_and_no_native_authority():
    b,s,r,t,u,basis,m,f,rev=fixture();raw=b.dumps();ns=b._owner.namespace
    pair=PhasePairPlan(s,r[0],basis,basis,(3,3),ratio=(1,2))
    q=ScopedPhaseAtom('q',s,r[0],basis,'explicit',(3,3));c=ScopedPhaseAtom('c',t,u[0],basis,'explicit',(3,3))
    multi=MultiScopePhasePlan('explicit',8,(q,c),(('q',1),),(('c',1),))
    plans=(m,f,pair,multi,rev)
    a=issue_geometry_advisory(b,namespace=ns,plans=plans);doc=decode(a.wire)
    assert a.batch.actual_calls==7 and a.batch.logical_calls>7 and len(doc['results'])==5
    assert a.native_c_fingerprint is None and a.native_zap_pin is None and a.native_role_lease is None and a.physical_resonance_tick is None
    assert not a.execution_permitted and not doc['execution_permitted']and not doc['native']['source_association_verified']
    assert all(x['cue_kind']=='external_hkb64_not_native_c' and len(x['external_hkb_cue64_sha'])==64 for x in doc['declared_queries'])
    assert any(x['from_role']=='object'for x in doc['declared_queries'])and any(x['from_role']=='observer'for x in doc['declared_queries'])
    assert verify_geometry_advisory(KnowledgeBody.loads(raw),namespace=ns,plans=plans,wire=a.wire)==a
    bad=bytearray(a.wire);bad[20]^=1
    assert verify_geometry_advisory(b,namespace=ns,plans=plans,wire=bytes(bad))is None and b.dumps()==raw
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['source']=='a:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    assert verify_geometry_advisory(b,namespace=ns,plans=plans,wire=a.wire)is None
    assert len(doc['source_proofs'])<=a.batch.logical_calls and len(full_batch_numeric_json(a.batch))>0

def test_advisory_preflight_refusal_never_native():
    b,s,r,t,u,basis,m,f,rev=fixture();ns=b._owner.namespace
    a=issue_geometry_advisory(b,namespace=ns,plans=(m,f),max_reads=1)
    assert a.batch.actual_calls==0 and not decode(a.wire)['results'] and not a.execution_permitted
