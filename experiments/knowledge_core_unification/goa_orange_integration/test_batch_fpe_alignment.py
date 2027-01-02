import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from .test_current_fpe_alignment import fixture
from .current_fpe_alignment import fit_current_fpe_alignment,project_current_fpe_alignment
from .batch_fpe_alignment import FPEProjectionRequest,batch_project_current_fpe_alignment

def _case():
    b,s,a,bb,p,*_=fixture()
    f=fit_current_fpe_alignment(b,namespace=b._owner.namespace,specs=s,basis_a=a,basis_b=bb,fit=p[:6],cal=p[6:9],permute=True,tolerance=1e-8)
    q=tuple(FPEProjectionRequest(i.left,(k,k))for i,k in zip(p[9:],(3,6,9,12,16,0)))
    return b,f.proof,q

def test_batch_exact_parity_budget_cold_stale():
    b,p,q=_case();raw=b.dumps()
    expected=tuple(project_current_fpe_alignment(b,proof=p,request=r.request,depths=r.depths,missing=r.missing)for r in q)
    batch=batch_project_current_fpe_alignment(b,proof=p,requests=q)
    assert batch.projections==expected and batch.source_calls==24 and sum(x.source_calls for x in expected)==114
    assert batch.source_bytes<sum(x.source_bytes for x in expected)
    assert batch_project_current_fpe_alignment(KnowledgeBody.loads(raw),proof=p,requests=q)==batch and b.dumps()==raw
    budget=batch_project_current_fpe_alignment(b,proof=p,requests=q,max_reads=23)
    assert budget.status=='insufficient_query_budget' and budget.source_calls==0
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['source']=='y:a0:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    stale=batch_project_current_fpe_alignment(b,proof=p,requests=q)
    assert stale.status=='stale_or_unqualified_alignment' and not stale.projections and stale.source_calls==18

def test_batch_rejects_duplicate_and_mutation(monkeypatch):
    b,p,q=_case();raw=b.dumps()
    with pytest.raises(ValueError):batch_project_current_fpe_alignment(b,proof=p,requests=(q[0],q[0]))
    original=KnowledgeBody.read
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['source']=='y:a0:0')
    def changed(self,pk):
        if self is b and pk==q[-1].request.packet:self.write(encode(dict(obs,revision=1)),expected_prior=0)
        return original(self,pk)
    monkeypatch.setattr(KnowledgeBody,'read',changed)
    with pytest.raises(ValueError,match='current source changed during batch'):
        batch_project_current_fpe_alignment(b,proof=p,requests=q)
