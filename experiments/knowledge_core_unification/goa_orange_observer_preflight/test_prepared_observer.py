"""Actual stock observer parity; prepared memo never stores native metadata."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import numpy as np
import pytest
from ..goa_orange_integration_review.test_prepared_geometry_batch import setup,revision,instrument
from ..goa_orange_integration.geometry_advisory import issue_geometry_advisory
from ..goa_orange_integration.prepared_geometry_batch import PreparedGeometryBatch
from ..goa_orange_native.test_role_bridge import fixture as native_fixture
from . import observer
from .prepared_observer import inspect_prepared_current_observer
from ziwago.memory import native_knowledge_port as port,native_role_resonance as rr
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort


@contextmanager
def actual(seed):
    torch=pytest.importorskip('torch')
    from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture
    with TemporaryDirectory()as td:
        root=Path(td);(root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in range(9)}));(root/'merges.txt').write_text('#version: 0.2\n')
        owner=fixture.owner(seed,root)
        try:
            bank=NativeKnowledgeCore(owner.moe_cortex.n_columns);view=CoordinateView(owner,bank);a=NKB2GeometryPort(owner,bank,view)
            rng=np.random.default_rng(seed);h=HarmonicCode.from_fields(bank.layout,[rng.normal(size=n)for n in bank.layout.roles]);other=HarmonicCode.from_fields(bank.layout,[rng.normal(size=n)for n in bank.layout.roles])
            yield owner,a,h,other,fixture.weight_sha
        finally:owner.close()


def stock(b,ns,plans,wire,a):return observer.inspect_current_observer(b,namespace=ns,plans=plans,wire=wire,receiver=a)

def prepared(b,ns,plans,wire,a,m):return inspect_prepared_current_observer(b,namespace=ns,plans=plans,wire=wire,receiver=a,prepared=m)


def neutral(x):
    n=x.inspection
    assert not x.execution_permitted and not x.reuse.execution_permitted and not n.execution_permitted and not n.actual_native_admission
    assert not n.source_authenticated and not n.source_association_verified and not n.old_skill_current_positive and n.native_role_lease is None
    assert n.physical_ticks_added==n.readout_changes==0
    if n.native is not None:assert n.native.physical_clock_incarnation is None and n.native.physical_resonance_tick is None and not n.native.source_association_verified


def test_real_fresh_Flat_source_only_zero_tick_observer_and_changed_C_not_cached(monkeypatch):
    b,ns,s,r,t,u,plans=setup();wire=issue_geometry_advisory(b,namespace=ns,plans=plans).wire;m=PreparedGeometryBatch(b,ns)
    reads,frames,fw=instrument(monkeypatch)
    with actual(48011)as(q,a,h,other,weight_sha):
        before=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint();raw=b.dumps()
        for i,source in enumerate((h,other)):
            with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False)as published:
                reads.clear();frames.clear();x=stock(b,ns,plans,wire,a);order=tuple(q for _,q,_ in reads);assert len(reads)==len(frames)
                reads.clear();frames.clear();y=prepared(b,ns,plans,wire,a,m);neutral(y)
                assert x==y.inspection and y.inspection.native.native_c_fingerprint==source.fingerprint
                assert y.inspection.status=='source_only_or_unaddressed_observer' and y.inspection.native.zap is None and not y.inspection.native.role_records
                assert tuple(q for _,q,_ in reads)==order and len(reads)==len(frames)==x.external_source_calls==y.reuse.actual_source_calls
                assert y.reuse.numeric_hits==(0 if i==0 else len(plans)) and y.reuse.frame_serializations==len(frames)
                assert not port._SESSION.get().windows and not port._SESSION.get().events
                # Caller opens actual source-only RoleWindow with test CA3
                # tensor; no physical step, delivery, finish or Event.
                import torch
                with port.knowledge_window(q,torch.ones((1,64)),0)as w:
                    assert not w.delivered and not w.frame_rows
                    z=prepared(b,ns,plans,wire,a,m);neutral(z)
                    assert z.inspection==stock(b,ns,plans,wire,a) and z.reuse.numeric_hits==len(plans)
                    assert z.inspection.native.native_c_fingerprint==source.fingerprint and z.inspection.native.zap is None
                    assert not w.delivered and not w.frame_rows
                assert published==[] and not port._SESSION.get().windows and not port._SESSION.get().events
            assert published==[] and port._SESSION.get()is None
        # No stock receiver active; all numeric hits, no native metadata reuse.
        z=prepared(b,ns,plans,wire,a,m);neutral(z);assert z.inspection==stock(b,ns,plans,wire,a)
        assert z.reuse.numeric_hits==len(plans) and z.inspection.native is None and z.inspection.status=='no_current_native_receiver'
        assert before==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()) and b.dumps()==raw and not a.bank.pages


def test_component_actual_acquired_window_ZAP_changes_independent_of_advisory_memo(monkeypatch):
    b,ns,s,r,t,u,plans=setup();wire=issue_geometry_advisory(b,namespace=ns,plans=plans).wire;m=PreparedGeometryBatch(b,ns)
    a,refs=native_fixture();lease=a.view.compose(*refs);torch=pytest.importorskip('torch');bank=a.bank.fingerprint()
    a.owner.chemistry=SimpleNamespace(tick=40,zone_atp=torch.tensor([.9,.05]),zone_ado=torch.zeros(2),phase='awake',s=SimpleNamespace(ach=.1,ne=.1,da=.1,ht=.1))
    def forbidden(*a,**kw):raise AssertionError('observer invoked physical delivery or new ZAP plan')
    monkeypatch.setattr(port,'local_afferent',forbidden)
    zaps=[]
    for i,energy in enumerate(([.9,.05],[.9,.9])):
        a.owner.chemistry.zone_atp=torch.tensor(energy)
        with a.open(lease,mode='observe',budget=2,record_dendrites=False):
            with port.knowledge_window(a.owner,torch.ones((1,64)),0)as w:
                with monkeypatch.context()as mk:
                    mk.setattr(a.bank,'plan',forbidden)
                    x=stock(b,ns,plans,wire,a);y=prepared(b,ns,plans,wire,a,m);neutral(y)
                assert y.inspection==x and y.reuse.numeric_hits==(0 if i==0 else len(plans))
                assert y.inspection.native.zap is not None and not y.inspection.native.zap.physical_delivery_performed
                assert len(y.inspection.native.role_records)==3 and y.inspection.native.native_c_fingerprint==lease.h.fingerprint
                zaps.append(y.inspection.native.zap.plan_pin)
                assert not w.delivered and not w.frame_rows and not w.local_rows
    assert zaps[0]!=zaps[1] and a.bank.fingerprint()==bank and a.owner.chemistry.tick==40
    # Stale wire still performs current HKB reissue but must not inspect native.
    revision(b,'a:0')
    with a.open(lease,mode='observe',record_dendrites=False):
        with monkeypatch.context()as mk:
            mk.setattr(observer,'_receiver',forbidden)
            x=prepared(b,ns,plans,wire,a,m);neutral(x)
        assert x.inspection.status=='external_advisory_stale_or_altered'and x.inspection.native is None and x.reuse.actual_source_calls==x.inspection.external_source_calls>0
