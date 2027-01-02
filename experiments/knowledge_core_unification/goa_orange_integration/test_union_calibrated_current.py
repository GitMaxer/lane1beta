from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set,project_current_contrastive_set
from .batch_current_contrastive_set import CalibratedSetRequest,batch_project_current_contrastive_set
from .contrastive_geometry_advisory import issue_contrastive_advisory,verify_contrastive_advisory

def test_full_union_calibrated_proof_and_advisory_cross_engine():
    b,s,F,C,x,y,p=fixture(groups=13);raw=b.dumps()
    m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_diagonal',regs=(.01,)).proof
    a=calibrate_current_contrastive_set(b,orientation=m,residual=C[12:],mode='rank')
    assert calibrate_current_contrastive_set(b,orientation=m,residual=C[12:],mode='rank',engine='union')==a
    q=dict(proof=a.proof,query=x[0],candidates=y[:4],query_group=11)
    assert project_current_contrastive_set(b,**q,engine='union')==project_current_contrastive_set(b,**q)
    base=issue_contrastive_advisory(b,**q);union=issue_contrastive_advisory(b,**q,engine='union')
    assert base==union and verify_contrastive_advisory(KnowledgeBody.loads(raw),**q,wire=base.wire,engine='union')==base
    requests=tuple(CalibratedSetRequest(z,y[:4],11)for z in x[:3])
    assert batch_project_current_contrastive_set(b,proof=a.proof,requests=requests,engine='union')==batch_project_current_contrastive_set(b,proof=a.proof,requests=requests)
    assert project_current_contrastive_set(b,**q,engine='union',max_reads=92).source_calls==0
    obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a9:0:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    assert verify_contrastive_advisory(b,**q,wire=base.wire,engine='union') is None
