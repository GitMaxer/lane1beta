"""Independent actual-source G94 byte parity and N45 requalification."""
from dataclasses import replace
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,Frame
from experiments.knowledge_core_unification.hkb.contract import decode,encode
from experiments.knowledge_core_unification.goa_orange_integration.geometry_advisory import issue_geometry_advisory,verify_geometry_advisory
from experiments.knowledge_core_unification.goa_orange_integration.prepared_geometry_batch import PreparedGeometryBatch
from experiments.knowledge_core_unification.goa_orange_integration import prepared_geometry_advisory as p
from experiments.knowledge_core_unification.goa_orange_integration_review.test_prepared_geometry_batch import setup,revision,instrument


def issue(b,ns,plans,memo,**kw):return p.issue_prepared_geometry_advisory(b,namespace=ns,plans=plans,prepared=memo,**kw)


def verify(b,ns,plans,memo,wire,**kw):return p.verify_prepared_geometry_advisory(b,namespace=ns,plans=plans,prepared=memo,wire=wire,**kw)


def neutral(w):
    assert not w.execution_permitted and not w.reuse.execution_permitted
    if w.advisory is not None:
        a=w.advisory;doc=decode(a.wire,8<<20)
        assert not a.execution_permitted and not a.source_authenticated and not doc['source_authenticated']and not doc['execution_permitted']
        assert a.native_c_fingerprint is a.native_zap_pin is a.native_role_lease is a.physical_resonance_tick is None
        assert doc['native']['source_association_verified']is False


def test_exact_all_plan_wire_proofs_fresh_actual_reads_alias_and_cold_owner(monkeypatch):
    b,ns,s,r,t,u,plans=setup();raw=b.dumps();reads,frames,fw=instrument(monkeypatch)
    stock=issue_geometry_advisory(b,namespace=ns,plans=plans);order=tuple(q for _,q,_ in reads);reads.clear();frames.clear()
    memo=PreparedGeometryBatch(b,ns);a=issue(b,ns,plans,memo);neutral(a)
    assert a.advisory==stock and a.advisory.wire==stock.wire and a.reuse.numeric_computations==7
    assert tuple(q for _,q,_ in reads)==order and len(reads)==len(frames)==a.reuse.actual_source_calls==a.reuse.frame_serializations
    reads.clear();frames.clear();z=verify(b,ns,plans,memo,stock.wire);neutral(z)
    assert z.matched and z.advisory==stock and z.reuse.numeric_hits==7 and z.reuse.numeric_computations==0
    assert tuple(q for _,q,_ in reads)==order and len(reads)==len(frames)==stock.batch.actual_calls
    assert z.reuse.actual_source_bytes==sum(len(q)+len(fw(f))for _,q,f in reads)==stock.batch.actual_source_bytes
    assert z.reuse.logical_calls==stock.batch.logical_calls and z.reuse.logical_source_bytes==stock.batch.logical_source_bytes
    # No mutable consumer result reaches the private numeric memo.
    object.__setattr__(z.advisory.batch.results[1],'status','tampered consumer value')
    assert issue(b,ns,plans,memo).advisory==stock
    alias=replace(plans[2],request=replace(plans[2].request,packet=b' '+plans[2].request.packet+b'\n'))
    alt=(*plans[:2],alias,*plans[3:]);reads.clear();frames.clear();z=verify(b,ns,alt,memo,stock.wire)
    assert z.matched and z.advisory==stock and z.reuse.numeric_hits==6 and z.reuse.numeric_computations==1
    assert tuple(q for _,q,_ in reads)==order
    clone=KnowledgeBody.loads(raw);reads.clear();frames.clear()
    with pytest.raises(ValueError):issue(clone,ns,plans,memo)
    with pytest.raises(ValueError):issue(b,'foreign',plans,memo)
    assert not reads and not frames
    cold=PreparedGeometryBatch(clone,ns);z=verify(clone,ns,plans,cold,stock.wire)
    assert z.matched and z.advisory==stock and z.reuse.numeric_hits==0 and z.reuse.numeric_computations==7
    assert tuple(q for _,q,_ in reads)==order and all(o is clone for o,_,_ in reads)
    memo.close();reads.clear()
    with pytest.raises(ValueError):issue(b,ns,plans,memo)
    assert not reads and b.dumps()==raw


def test_preflight_invalid_later_and_stale_wire_exact_live_accounting(monkeypatch):
    b,ns,s,r,t,u,plans=setup();memo=PreparedGeometryBatch(b,ns);old=issue(b,ns,plans,memo).advisory
    reads,frames,fw=instrument(monkeypatch)
    malformed=(*plans[:-1],replace(plans[-1],depths=(3,)))
    with pytest.raises(ValueError):issue(b,ns,malformed,memo)
    with pytest.raises(ValueError):verify(b,ns,plans,memo,b'')
    with pytest.raises(ValueError):issue(b,ns,plans,object())
    assert not reads and not frames
    refused=issue(b,ns,plans,memo,max_reads=1);neutral(refused)
    assert refused.advisory==issue_geometry_advisory(b,namespace=ns,plans=plans,max_reads=1) and refused.reuse.actual_source_calls==0 and not reads
    exact_refusal=verify(b,ns,plans,memo,refused.advisory.wire,max_reads=1)
    assert exact_refusal.matched and exact_refusal.advisory==refused.advisory and exact_refusal.reuse.actual_source_calls==0 and not reads
    altered=bytearray(old.wire);altered[20]^=1
    v=verify(b,ns,plans,memo,bytes(altered));neutral(v)
    assert not v.matched and v.advisory is None and v.reuse.numeric_hits==7 and len(reads)==len(frames)==old.batch.actual_calls
    revision(b,'b:0');reads.clear();frames.clear()
    fresh=issue_geometry_advisory(b,namespace=ns,plans=plans);order=tuple(q for _,q,_ in reads);reads.clear();frames.clear()
    stale=verify(b,ns,plans,memo,old.wire);neutral(stale)
    assert not stale.matched and stale.advisory is None and stale.reuse.numeric_computations==2 and stale.reuse.numeric_hits==5
    assert tuple(q for _,q,_ in reads)==order and len(reads)==len(frames)==fresh.batch.actual_calls
    assert verify_geometry_advisory(b,namespace=ns,plans=plans,wire=old.wire)is None
    yes=verify(b,ns,plans,memo,fresh.wire);assert yes.matched and yes.advisory==fresh and yes.reuse.numeric_hits==7


def test_source_and_plan_mutation_during_canonical_serialization_refuse(monkeypatch):
    b,ns,s,r,t,u,plans=setup();memo=PreparedGeometryBatch(b,ns);old=issue(b,ns,plans,memo).advisory;stock=p._advisory_from_batch
    def source_changed(*args):
        out=stock(*args);revision(b,'c:0');return out
    with monkeypatch.context()as mk:
        mk.setattr(p,'_advisory_from_batch',source_changed)
        with pytest.raises(ValueError,match='current source changed during prepared advisory'):issue(b,ns,plans,memo)
    current=issue(b,ns,plans,memo);assert current.advisory==issue_geometry_advisory(b,namespace=ns,plans=plans) and current.advisory.wire!=old.wire and current.reuse.numeric_computations>0
    prior=plans[2].depths
    def plan_changed(*args):
        out=stock(*args);object.__setattr__(plans[2],'depths',(4,4));return out
    try:
        with monkeypatch.context()as mk:
            mk.setattr(p,'_advisory_from_batch',plan_changed)
            with pytest.raises(ValueError,match='prepared advisory plan changed during serialization'):issue(b,ns,plans,memo)
    finally:object.__setattr__(plans[2],'depths',prior)
    assert issue(b,ns,plans,memo).advisory==current.advisory


def test_no_cache_budget_remains_exact_advisory_not_implicit_authority(monkeypatch):
    b,ns,s,r,t,u,plans=setup();memo=PreparedGeometryBatch(b,ns,max_bytes=0);stock=issue_geometry_advisory(b,namespace=ns,plans=plans)
    reads,frames,fw=instrument(monkeypatch)
    for i in range(2):
        reads.clear();frames.clear();x=verify(b,ns,plans,memo,stock.wire);neutral(x)
        assert x.matched and x.advisory==stock and x.reuse.cached_plans==x.reuse.cached_bytes_proxy==x.reuse.numeric_hits==0
        assert x.reuse.numeric_computations==len(plans) and len(reads)==len(frames)==stock.batch.actual_calls
