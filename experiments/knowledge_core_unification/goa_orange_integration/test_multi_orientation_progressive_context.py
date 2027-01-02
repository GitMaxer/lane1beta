from dataclasses import replace
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set
from .batch_current_progressive_set import ProgressiveSetRequest,batch_progressive_current_interval_set
from .multi_calibrated_progressive_context import CalibratedProgressiveContext
from .multi_orientation_progressive_context import batch_multi_orientation_progressive_sets

def setup():
    b,s,F,C,x,y,p=fixture(groups=20)
    plans=(ProgressiveSetRequest(x[0],y[:4],18,64),ProgressiveSetRequest(x[4],y[4:],19,32))
    ctx=[]
    for mode,cal in zip(('raw_diagonal','cross_diagonal','cross_full'),('rank','gap','normalized_gap')):
        m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode=mode,regs=(.01,)).proof
        proof=calibrate_current_contrastive_set(b,orientation=m,residual=C[12:],mode=cal,engine='union').proof
        ctx.append(CalibratedProgressiveContext(mode,proof,plans))
    return b,tuple(ctx)

def test_actual_distinct_model_source_parity_and_cold(monkeypatch):
    b,contexts=setup();raw=b.dumps()
    expected=tuple(batch_progressive_current_interval_set(b,proof=c.proof,requests=c.requests)for c in contexts)
    original=KnowledgeBody.read;counts=[0,0]
    def counted(self,packet):
        f=original(self,packet)
        if self is b:counts[0]+=1;counts[1]+=len(packet)+len(f.wire())
        return f
    monkeypatch.setattr(KnowledgeBody,'read',counted)
    r=batch_multi_orientation_progressive_sets(b,contexts=contexts)
    assert r.status=='complete' and r.models_derived==3 and r.residual_rank_batches==3 and tuple(counts)==(r.source_calls,r.source_bytes)
    assert r.source_calls==r.model_source_calls+sum(z.actual_new_source_calls for z in r.contexts)
    assert r.source_bytes==r.model_source_bytes+sum(z.actual_new_source_bytes for z in r.contexts)
    assert (r.source_calls,r.source_bytes)==(expected[0].source_calls,expected[0].source_bytes)
    for a,v in zip(r.contexts,expected,strict=True):
        assert tuple(z.result for z in a.items)==tuple(z.result for z in v.items)
        assert (a.standalone_equivalent_source_calls,a.standalone_equivalent_source_bytes)==(v.source_calls,v.source_bytes)
    assert r.contexts[1].actual_new_source_calls==0 and r.contexts[1].residual_ranks_recomputed
    assert batch_multi_orientation_progressive_sets(KnowledgeBody.loads(raw),contexts=contexts)==r and b.dumps()==raw and not r.execution_permitted
    counts[:]=[0,0]
    assert batch_multi_orientation_progressive_sets(b,contexts=contexts,max_reads=r.source_calls-1).source_calls==0 and counts==[0,0]

def test_wrong_local_model_does_not_poison_other_contexts_and_revision_stales_all():
    b,contexts=setup();raw=b.dumps();old=batch_multi_orientation_progressive_sets(b,contexts=contexts)
    a=contexts[0];different=replace(a.proof.orientation,selection_mrr=a.proof.orientation.selection_mrr+.01)
    bad=replace(a,proof=replace(a.proof,orientation=different))
    now=batch_multi_orientation_progressive_sets(b,contexts=(bad,*contexts[1:]))
    assert now.status=='complete' and now.contexts[0].status=='stale_or_unqualified_model' and not now.contexts[0].items
    for i in (1,2):assert tuple(z.result for z in now.contexts[i].items)==tuple(z.result for z in old.contexts[i].items)
    obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    stale=batch_multi_orientation_progressive_sets(b,contexts=contexts)
    assert stale.status=='stale_or_unqualified_model' and stale.source_calls==stale.model_source_calls and all(not z.items for z in stale.contexts)

def test_fence_and_different_support_rejected(monkeypatch):
    b,contexts=setup();raw=b.dumps()
    a=contexts[-1];different=replace(a.proof.orientation,fit=a.proof.orientation.fit[:-1])
    with pytest.raises(ValueError,match='identical typed FIT/SEL'):
        batch_multi_orientation_progressive_sets(b,contexts=(*contexts[:-1],replace(a,proof=replace(a.proof,orientation=different))))
    original=KnowledgeBody.read;obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
    def changed(self,pk):
        if self is b and pk==a.requests[-1].candidates[-1].packet:self.write(encode(dict(obs,revision=1)),expected_prior=0)
        return original(self,pk)
    monkeypatch.setattr(KnowledgeBody,'read',changed)
    with pytest.raises(ValueError,match='current source changed during batch'):batch_multi_orientation_progressive_sets(b,contexts=contexts)
