import pytest
from dataclasses import asdict,replace
from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set
from .current_progressive_interval_set import progressive_current_interval_set
from .batch_current_progressive_set import ProgressiveSetRequest,batch_progressive_current_interval_set

def setup():
    b,s,F,C,x,y,p=fixture(groups=20)
    m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_diagonal',regs=(.01,)).proof
    cal=calibrate_current_contrastive_set(b,orientation=m,residual=C[12:],mode='normalized_gap',engine='union').proof
    plans=(ProgressiveSetRequest(x[0],y[:4],18,64),ProgressiveSetRequest(x[1],y[:4],18,32),
           ProgressiveSetRequest(x[4],y[4:],19,64),ProgressiveSetRequest(x[0],y[:4],18,16,policy='fixed_query'))
    return b,cal,plans

def direct(b,cal,q):
    return progressive_current_interval_set(b,proof=cal,**{k:getattr(q,k)for k in q.__dataclass_fields__})

def test_exact_batch_source_and_cold_parity_includes_actual_reads(monkeypatch):
    b,cal,plans=setup();raw=b.dumps()
    expected=tuple(direct(b,cal,q)for q in plans)
    original=KnowledgeBody.read;counts=[0,0]
    def counted(self,packet):
        f=original(self,packet)
        if self is b:counts[0]+=1;counts[1]+=len(packet)+len(f.wire())
        return f
    monkeypatch.setattr(KnowledgeBody,'read',counted)
    r=batch_progressive_current_interval_set(b,proof=cal,requests=plans)
    assert r.status=='complete' and tuple(z.result for z in r.items)==expected
    assert tuple(counts)==(r.source_calls,r.source_bytes)
    assert r.source_calls==r.shared_source_calls+sum(z.actual_new_source_calls for z in r.items)
    assert r.source_bytes==r.shared_source_bytes+sum(z.actual_new_source_bytes for z in r.items)
    assert r.standalone_equivalent_source_calls==sum(v.source_calls for v in expected)>r.source_calls
    assert r.standalone_equivalent_source_bytes==sum(v.source_bytes for v in expected)>r.source_bytes
    assert r.items[-1].actual_new_source_calls==0 and r.items[-1].residual_and_plan_dependencies==r.items[0].residual_and_plan_dependencies
    assert batch_progressive_current_interval_set(KnowledgeBody.loads(raw),proof=cal,requests=plans)==r and b.dumps()==raw and not r.execution_permitted
    counts[:]=[0,0]
    refusal=batch_progressive_current_interval_set(b,proof=cal,requests=plans,max_reads=r.source_calls-1)
    assert refusal.status=='insufficient_read_budget' and counts==[0,0] and not refusal.items

def test_local_source_refusal_and_stale_shared_calibration():
    b,cal,plans=setup();raw=b.dumps()
    for source in ('y:yheld0:0:0','y:yheld0:0:1'):
        obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']==source)
        b.write(encode(dict(obs,revision=1,present=False,after={})),expected_prior=0)
    r=batch_progressive_current_interval_set(b,proof=cal,requests=plans)
    assert r.status=='complete' and tuple(z.result for z in r.items)==tuple(direct(b,cal,q)for q in plans)
    assert r.items[0].result.status=='unresolved_candidate_inventory' and not r.items[0].result.guaranteed_numeric_inclusion
    assert r.items[2].result.status!='unresolved_candidate_inventory'
    obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    stale=batch_progressive_current_interval_set(b,proof=cal,requests=plans)
    assert stale.status=='stale_or_unqualified_residual' and not stale.items

def test_current_fence_and_invalid_overlap(monkeypatch):
    b,cal,plans=setup();raw=b.dumps()
    bad=replace(plans[0],query=cal.orientation.fit[0].left)
    with pytest.raises(ValueError):batch_progressive_current_interval_set(b,proof=cal,requests=(bad,))
    obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
    original=KnowledgeBody.read
    def changed(self,pk):
        if self is b and pk==plans[2].candidates[-1].packet:self.write(encode(dict(obs,revision=1)),expected_prior=0)
        return original(self,pk)
    monkeypatch.setattr(KnowledgeBody,'read',changed)
    with pytest.raises(ValueError,match='current source changed during batch'):
        batch_progressive_current_interval_set(b,proof=cal,requests=plans)
