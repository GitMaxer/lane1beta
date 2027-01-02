import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_orientation_family import OrientationFamilyArm,fit_current_orientation_family

def args():
    b,s,F,C,x,y,p=fixture()
    arms=tuple(OrientationFamilyArm(mode,mode,(.01,.1),128)for mode in ('raw_diagonal','cross_diagonal','cross_full'))
    return b,dict(namespace=b._owner.namespace,specs=s,fit=F,select=C,arms=arms,serving_budget_bytes=64)

def test_family_exact_independent_proofs_and_actual_source_once(monkeypatch):
    b,kw=args();raw=b.dumps()
    expected=tuple(fit_current_contrastive(b,namespace=kw['namespace'],specs=kw['specs'],fit=kw['fit'],select=kw['select'],mode=a.mode,regs=a.regs,maxiter=a.maxiter)for a in kw['arms'])
    original=KnowledgeBody.read;counts=[0,0]
    def counted(self,packet):
        f=original(self,packet)
        if self is b:counts[0]+=1;counts[1]+=len(packet)+len(f.wire())
        return f
    monkeypatch.setattr(KnowledgeBody,'read',counted)
    r=fit_current_orientation_family(b,**kw)
    assert tuple(z.proof for z in r.items)==tuple(z.proof for z in expected)
    assert tuple(counts)==(r.source_calls,r.source_bytes)==(expected[0].source_calls,expected[0].source_bytes)
    assert r.standalone_equivalent_source_calls==sum(z.source_calls for z in expected)
    assert r.standalone_equivalent_source_bytes==sum(z.source_bytes for z in expected)
    assert not r.items[-1].eligible_under_budget and not r.execution_permitted
    qualified=[z for z in r.items if z.eligible_under_budget]
    if qualified:assert r.selected_key==max(qualified,key=lambda z:(z.proof.selection_mrr,-z.proof.model.model_bytes)).key
    else:assert r.status=='no_converged_arm_under_budget' and r.selected_key is None
    assert fit_current_orientation_family(KnowledgeBody.loads(raw),**kw)==r and b.dumps()==raw
    counts[:]=[0,0]
    assert fit_current_orientation_family(b,**kw,max_reads=r.source_calls-1).source_calls==0 and counts==[0,0]

def test_budget_change_only_selection_and_source_revision_requalifies():
    b,kw=args();raw=b.dumps();r=fit_current_orientation_family(b,**kw)
    tiny=fit_current_orientation_family(b,**dict(kw,serving_budget_bytes=1))
    assert tuple(z.proof for z in tiny.items)==tuple(z.proof for z in r.items) and tiny.selected_key is None
    obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    changed=fit_current_orientation_family(b,**kw)
    assert all(x.proof.binding_sha!=y.proof.binding_sha for x,y in zip(r.items,changed.items,strict=True))
    assert changed.source_binding_sha!=r.source_binding_sha

def test_mutation_failed_closed_and_bad_policy(monkeypatch):
    b,kw=args();raw=b.dumps()
    with pytest.raises(ValueError):fit_current_orientation_family(b,**dict(kw,arms=kw['arms']+(kw['arms'][0],)))
    original=KnowledgeBody.read;obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
    def changed(self,pk):
        if self is b and pk==kw['select'][-1].right.packet:self.write(encode(dict(obs,revision=1)),expected_prior=0)
        return original(self,pk)
    monkeypatch.setattr(KnowledgeBody,'read',changed)
    with pytest.raises(ValueError,match='current source changed during batch'):fit_current_orientation_family(b,**kw)
