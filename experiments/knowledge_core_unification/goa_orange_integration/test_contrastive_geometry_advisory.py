from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set
from .contrastive_geometry_advisory import issue_contrastive_advisory,verify_contrastive_advisory

def test_advisory_raw_current_proof_and_stale_refusal():
    b,s,F,C,x,y,p=fixture();raw=b.dumps()
    a=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C,mode='cross_diagonal',regs=(.01,))
    v=issue_contrastive_advisory(b,proof=a.proof,query=x[0],candidates=y[:4]);doc=decode(v.wire,8<<20)
    assert doc['version']=='goa.contrastive-advisory.v1' and doc['actual_source_calls']==77 and len(doc['source_proofs'])==77
    assert all(r['cue_kind']=='external_hkb64_not_native_c'for r in doc['declared_queries']) and doc['native']['native_c_fingerprint'] is None and not v.execution_permitted
    assert verify_contrastive_advisory(KnowledgeBody.loads(raw),proof=a.proof,query=x[0],candidates=y[:4],wire=v.wire)==v
    obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    stale=issue_contrastive_advisory(b,proof=a.proof,query=x[0],candidates=y[:4]);d=decode(stale.wire,8<<20)
    assert stale.status=='stale_or_unqualified_model' and d['model'] is None and not d['source_proofs'] and not d['execution_permitted']

def test_advisory_current_residual_source_proofs_dedup():
    b,s,F,C,x,y,p=fixture(groups=13)
    a=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_diagonal',regs=(.01,))
    c=calibrate_current_contrastive_set(b,orientation=a.proof,residual=C[12:],mode='rank')
    v=issue_contrastive_advisory(b,proof=c.proof,query=x[0],candidates=y[:4],query_group=11)
    doc=decode(v.wire,8<<20)
    assert doc['actual_source_calls']==93 and len(doc['source_proofs'])==93 and doc['calibration']['group_count']==2 and doc['calibration']['threshold'] is None
    assert len(doc['calibration']['residual_source_refs'])==8 and sum(map(len,doc['calibration']['residual_source_refs']))==40
    assert doc['calibration']['selected']==[r.anchor for r in y[:4]]
    assert not v.source_authenticated and not doc['calibration']['exchangeability_verified']

def test_calibrated_query_group_is_bound_not_substitutable():
    b,s,F,C,x,y,p=fixture(groups=13)
    a=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_diagonal',regs=(.01,))
    proof=calibrate_current_contrastive_set(b,orientation=a.proof,residual=C[12:],mode='rank').proof
    left=issue_contrastive_advisory(b,proof=proof,query=x[0],candidates=y[:4],query_group=11)
    right=issue_contrastive_advisory(b,proof=proof,query=x[0],candidates=y[:4],query_group=12)
    l=decode(left.wire,8<<20);r=decode(right.wire,8<<20)
    assert l['query_group']==11 and r['query_group']==12 and l['projection_binding']!=r['projection_binding']
    assert verify_contrastive_advisory(b,proof=proof,query=x[0],candidates=y[:4],query_group=12,wire=left.wire)is None
