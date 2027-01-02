from dataclasses import replace
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set
from .batch_current_progressive_set import ProgressiveSetRequest,batch_progressive_current_interval_set
from .multi_calibrated_progressive_context import CalibratedProgressiveContext,batch_contextual_progressive_sets

def setup(split=False):
    b,s,F,C,x,y,p=fixture(groups=20)
    m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_diagonal',regs=(.01,)).proof
    plans=(ProgressiveSetRequest(x[0],y[:4],18,64),ProgressiveSetRequest(x[4],y[4:],19,32))
    ctx=[]
    for i,mode in enumerate(('rank','gap','normalized_gap')):
        residual=C[12:] if not split else C[12:28] if i==0 else C[28:]
        proof=calibrate_current_contrastive_set(b,orientation=m,residual=residual,mode=mode,risk=(1,3)if split else(1,10),engine='union').proof
        assert proof is not None
        ctx.append(CalibratedProgressiveContext(mode,proof,plans))
    return b,tuple(ctx)

def test_same_current_orientation_multi_calibration_exact_and_single_actual_source_epoch(monkeypatch):
    b,contexts=setup();raw=b.dumps()
    expected=tuple(batch_progressive_current_interval_set(b,proof=c.proof,requests=c.requests)for c in contexts)
    original=KnowledgeBody.read;counts=[0,0]
    def counted(self,packet):
        f=original(self,packet)
        if self is b:counts[0]+=1;counts[1]+=len(packet)+len(f.wire())
        return f
    monkeypatch.setattr(KnowledgeBody,'read',counted)
    r=batch_contextual_progressive_sets(b,contexts=contexts)
    assert r.status=='complete' and r.residual_rank_batches==1 and tuple(counts)==(r.source_calls,r.source_bytes)
    assert r.source_calls==r.model_source_calls+sum(c.actual_new_source_calls for c in r.contexts)
    assert r.source_bytes==r.model_source_bytes+sum(c.actual_new_source_bytes for c in r.contexts)
    assert r.source_calls==expected[0].source_calls and r.source_bytes==expected[0].source_bytes
    for actual,base in zip(r.contexts,expected,strict=True):
        assert tuple(x.result for x in actual.items)==tuple(x.result for x in base.items)
        assert actual.standalone_equivalent_source_calls==base.source_calls and actual.standalone_equivalent_source_bytes==base.source_bytes
    assert not r.contexts[1].residual_ranks_recomputed and r.contexts[1].actual_new_source_calls==0
    assert batch_contextual_progressive_sets(KnowledgeBody.loads(raw),contexts=contexts)==r and b.dumps()==raw and not r.execution_permitted
    counts[:]=[0,0]
    assert batch_contextual_progressive_sets(b,contexts=contexts,max_reads=r.source_calls-1).source_calls==0 and counts==[0,0]

def test_distinct_residual_source_revision_isolated_to_context():
    b,contexts=setup(split=True);raw=b.dumps()
    old=batch_contextual_progressive_sets(b,contexts=contexts)
    assert old.residual_rank_batches==2 and all(c.status=='complete'for c in old.contexts)
    obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a9:0:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    now=batch_contextual_progressive_sets(b,contexts=contexts)
    assert now.status=='complete' and now.contexts[0].status=='stale_or_unqualified_residual' and not now.contexts[0].items
    for i in (1,2):
        assert tuple(x.result for x in now.contexts[i].items)==tuple(x.result for x in old.contexts[i].items)
    assert now.residual_rank_batches==2
    obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    stale=batch_contextual_progressive_sets(b,contexts=contexts)
    assert stale.status=='stale_or_unqualified_model' and not stale.contexts

def test_mutation_and_wrong_orientation_rejected(monkeypatch):
    b,contexts=setup();raw=b.dumps()
    with pytest.raises(ValueError):batch_contextual_progressive_sets(b,contexts=(contexts[0],replace(contexts[1],key=contexts[0].key)))
    different=replace(contexts[1].proof.orientation,selection_mrr=contexts[1].proof.orientation.selection_mrr+.01)
    other=replace(contexts[1],proof=replace(contexts[1].proof,orientation=different))
    with pytest.raises(ValueError,match='identical current orientation'):batch_contextual_progressive_sets(b,contexts=(contexts[0],other))
    original=KnowledgeBody.read;obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
    def changed(self,pk):
        if self is b and pk==contexts[-1].requests[-1].candidates[-1].packet:self.write(encode(dict(obs,revision=1)),expected_prior=0)
        return original(self,pk)
    monkeypatch.setattr(KnowledgeBody,'read',changed)
    with pytest.raises(ValueError,match='current source changed during batch'):
        batch_contextual_progressive_sets(b,contexts=contexts)
