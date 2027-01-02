from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set,project_current_contrastive_set
from .batch_current_contrastive_set import CalibratedSetRequest,batch_project_current_contrastive_set

def comparable(r):
    return r.status,r.candidates,r.ranking,r.proof_sha,r.binding_sha

def test_actual_current_calibrated_batch_exact_cold_and_stale():
    b,s,F,C,x,y,p=fixture(groups=13);raw=b.dumps()
    a=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_diagonal',regs=(.01,))
    proof=calibrate_current_contrastive_set(b,orientation=a.proof,residual=C[12:],mode='rank').proof
    q=tuple(CalibratedSetRequest(z,y[:4],11)for z in x[:3])
    serial=tuple(project_current_contrastive_set(b,proof=proof,query=r.query,candidates=r.candidates,query_group=r.query_group)for r in q)
    batch=batch_project_current_contrastive_set(b,proof=proof,requests=q)
    assert tuple(map(comparable,batch.results))==tuple(map(comparable,serial)) and batch.source_calls==95 and sum(r.source_calls for r in serial)==279
    assert batch.source_bytes<sum(r.source_bytes for r in serial) and not batch.execution_permitted
    assert batch_project_current_contrastive_set(KnowledgeBody.loads(raw),proof=proof,requests=q)==batch and b.dumps()==raw
    assert batch_project_current_contrastive_set(b,proof=proof,requests=q,max_reads=94).source_calls==0
    obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a9:0:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    assert batch_project_current_contrastive_set(b,proof=proof,requests=q).status=='stale_or_unqualified_residual'
