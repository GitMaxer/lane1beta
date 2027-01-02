import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive,rank_current_contrastive
from .batch_current_contrastive import ContrastiveRankRequest,batch_rank_current_contrastive

def test_exact_batch_cold_read_budget_and_stale():
    b,s,F,C,x,y,p=fixture();raw=b.dumps();a=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C,mode='cross_diagonal',regs=(.01,))
    q=tuple(ContrastiveRankRequest(z,y[:4])for z in x[:3])
    expect=tuple(rank_current_contrastive(b,proof=a.proof,query=r.query,candidates=r.candidates)for r in q)
    result=batch_rank_current_contrastive(b,proof=a.proof,requests=q)
    assert result.rankings==expect and result.source_calls==79 and sum(r.source_calls for r in expect)==231
    assert result.source_bytes<sum(r.source_bytes for r in expect)and not result.execution_permitted
    assert batch_rank_current_contrastive(KnowledgeBody.loads(raw),proof=a.proof,requests=q)==result and b.dumps()==raw
    assert batch_rank_current_contrastive(b,proof=a.proof,requests=q,max_reads=78).source_calls==0
    obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    assert batch_rank_current_contrastive(b,proof=a.proof,requests=q).status=='stale_or_unqualified_model'

def test_batch_mutation_in_late_plan(monkeypatch):
    b,s,F,C,x,y,p=fixture();raw=b.dumps();a=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C,mode='cross_diagonal',regs=(.01,))
    q=(ContrastiveRankRequest(x[0],y[:4]),ContrastiveRankRequest(x[-1],y[-4:]))
    original=KnowledgeBody.read
    obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
    def changed(self,pk):
        if self is b and pk==y[-1].packet:self.write(encode(dict(obs,revision=1)),expected_prior=0)
        return original(self,pk)
    monkeypatch.setattr(KnowledgeBody,'read',changed)
    with pytest.raises(ValueError,match='current source changed during batch'):batch_rank_current_contrastive(b,proof=a.proof,requests=q)
