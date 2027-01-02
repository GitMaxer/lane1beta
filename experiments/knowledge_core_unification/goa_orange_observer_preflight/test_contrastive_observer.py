"""Independent actual G105 source reissue and actual stock N46 metadata."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from contextlib import contextmanager
import json
import numpy as np
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode
from ..goa_orange_integration.test_current_contrastive_atlas import fixture
from ..goa_orange_integration.current_contrastive_atlas import fit_current_contrastive
from ..goa_orange_integration.current_contrastive_set import calibrate_current_contrastive_set,project_current_contrastive_set
from ..goa_orange_integration.contrastive_geometry_advisory import issue_contrastive_advisory,verify_contrastive_advisory
from ..goa_orange_integration_review.test_prepared_geometry_batch import instrument
from ..goa_orange_native.test_role_bridge import fixture as native_fixture
from .test_observer import external as g94_external,call as g94_call
from . import contrastive_observer as co
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort


def current(seed=49021,groups=11,calibrated=False):
    b,s,F,C,x,y,p=fixture(seed=seed,groups=groups)
    selected=C[:12]if calibrated else C
    model=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=selected,mode='cross_diagonal',regs=(.01,)).proof
    assert model is not None
    proof=calibrate_current_contrastive_set(b,orientation=model,residual=C[12:],mode='rank').proof if calibrated else model
    group=groups-2 if calibrated else None
    args=dict(proof=proof,query=x[0],candidates=y[:4],query_group=group)
    wire=issue_contrastive_advisory(b,**args).wire
    return b,args,wire


def observe(ext,a,**kw):
    b,args,wire=ext
    return co.inspect_current_contrastive_observer(b,**(args|kw),wire=wire,receiver=a)


def neutral(x):
    assert not x.execution_permitted and not x.actual_native_admission and not x.source_authenticated and not x.source_association_verified
    assert not x.old_skill_current_positive and not x.factual_match_verified and x.native_role_lease is None
    assert x.physical_ticks_added==x.readout_changes==0
    assert any('C1_original_selected' in v for v in x.missing)and any('E1_independently_current_distinct_old_skill' in v for v in x.missing)
    if x.native is not None:
        assert x.native.physical_clock_incarnation is None and x.native.physical_resonance_tick is None and not x.native.source_association_verified
    if x.ranking is not None:assert not x.ranking.factual_match_verified and not x.ranking.execution_permitted
    if x.calibration is not None:assert not x.calibration.exchangeability_verified and not x.calibration.factual_match_verified and not x.calibration.execution_permitted


@contextmanager
def actual(seed):
    torch=pytest.importorskip('torch')
    from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture as native
    with TemporaryDirectory()as td:
        root=Path(td);(root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in range(9)}));(root/'merges.txt').write_text('#version: 0.2\n')
        q=native.owner(seed,root)
        try:
            bank=NativeKnowledgeCore(q.moe_cortex.n_columns);view=CoordinateView(q,bank);a=NKB2GeometryPort(q,bank,view)
            rng=np.random.default_rng(seed);h=HarmonicCode.from_fields(bank.layout,[rng.normal(size=n)for n in bank.layout.roles]);other=HarmonicCode.from_fields(bank.layout,[rng.normal(size=n)for n in bank.layout.roles])
            yield q,a,h,other,native.weight_sha
        finally:q.close()


def test_real_fresh_Flat_stock_source_only_G94_G105_metadata_parity_and_actual_reads(monkeypatch):
    ext=current();b,args,wire=ext;raw=b.dumps();old=g94_external();reads,frames,fw=instrument(monkeypatch)
    with actual(49011)as(q,a,h,other,weight_sha):
        initial=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
        for source in (h,other):
            with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False)as published:
                reads.clear();frames.clear();stock=verify_contrastive_advisory(b,**args,wire=wire);order=tuple(pk for _,pk,_ in reads)
                assert stock is not None and len(reads)==len(frames)==77
                reads.clear();frames.clear();x=observe(ext,a);neutral(x)
                assert x.status=='source_only_or_unaddressed_observer'and x.external_status=='numeric_ranking_only'and x.native.native_c_fingerprint==source.fingerprint
                assert x.model is not None and x.ranking is not None and x.calibration is None and len(x.external_proofs)==77
                assert len(x.model.support_refs)==36 and len(x.ranking.rows)==4 and x.ranking.identity_matches==()
                assert tuple(pk for _,pk,_ in reads)==order and x.external_source_calls==len(reads)==len(frames)==77
                assert x.external_source_bytes==sum(len(pk)+len(fw(f))for _,pk,f in reads)
                assert x.native==g94_call(old,a).native # same live stock metadata, unrelated geometry interfaces
                assert x.native.zap is None and not x.native.role_records and not port._SESSION.get().events and not port._SESSION.get().windows
            assert published==[] and port._SESSION.get()is None
        assert initial==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and raw==b.dumps()
        x=observe(ext,a);neutral(x);assert x.status=='no_current_native_receiver'and x.native is None


def test_actual_acquired_component_metadata_and_finite_calibrated_current_group(monkeypatch):
    ext=current(seed=49023,groups=20,calibrated=True);b,args,wire=ext;old=g94_external();a,refs=native_fixture();lease=a.view.compose(*refs)
    torch=pytest.importorskip('torch');a.owner.chemistry=SimpleNamespace(tick=40,zone_atp=torch.tensor([.9,.05]),zone_ado=torch.zeros(2),phase='awake',s=SimpleNamespace(ach=.1,ne=.1,da=.1,ht=.1));bank=a.bank.fingerprint()
    def forbidden(*a,**kw):raise AssertionError('observer tried new ZAP plan, delivery or learning')
    monkeypatch.setattr(port,'local_afferent',forbidden);monkeypatch.setattr(port.Session,'learn_observed',forbidden)
    with a.open(lease,mode='observe',budget=2,record_dendrites=False):
        with port.knowledge_window(a.owner,torch.ones((1,64)),0)as w:
            with monkeypatch.context()as mk:
                mk.setattr(a.bank,'plan',forbidden)
                x=observe(ext,a);stock=g94_call(old,a)
            neutral(x);assert x.status=='native_observe_metadata_only'and x.external_status=='candidate_set_only'and x.native==stock.native
            assert x.calibration is not None and x.calibration.query_group==18 and x.calibration.threshold is not None and x.calibration.group_count==9
            assert x.calibration.projection_binding_sha==project_current_contrastive_set(b,**args).binding_sha
            assert x.external_source_calls==149 and len(x.external_proofs)==149 and x.native.zap is not None and x.native.zap.active_zones==(0,)
            assert len(x.native.role_records)==3 and x.native.zap.deferred_roles==('relation',)and not w.delivered and not w.frame_rows
            assert all(i in {r.anchor for r in x.ranking.rows}for i in x.calibration.selected_candidates)
        assert not port._SESSION.get().windows and not port._SESSION.get().events
    assert a.bank.fingerprint()==bank and a.owner.chemistry.tick==40


def test_insufficient_groups_exact_group_binding_substitution_and_stale_residual(monkeypatch):
    ext=current(seed=49027,groups=13,calibrated=True);b,args,wire=ext;a,refs=native_fixture();lease=a.view.compose(*refs)
    doc=decode(wire,8<<20);assert doc['query_group']==11 and doc['projection_binding'] is not None
    other_args=args|dict(query_group=12);other=issue_contrastive_advisory(b,**other_args)
    assert other.wire!=wire and decode(other.wire,8<<20)['projection_binding']!=doc['projection_binding']
    assert verify_contrastive_advisory(b,**other_args,wire=wire)is None
    reads,frames,fw=instrument(monkeypatch)
    with a.open(lease,mode='observe',record_dendrites=False):
        x=observe(ext,a);neutral(x);assert x.external_status=='insufficient_groups_full_set'and x.native is not None
        assert x.calibration.threshold is None and x.calibration.group_count==2 and x.calibration.selected_candidates==tuple(r.anchor for r in args['candidates'])
        assert 'calibration_insufficient_groups_full_explicit_set'in x.missing and x.external_source_calls==len(reads)==len(frames)==93
        reads.clear();frames.clear();z=observe(ext,a,query_group=12);neutral(z)
        assert z.status=='contrastive_advisory_stale_or_altered'and z.native is None and z.external_source_calls==len(reads)==len(frames)==93
        reads.clear()
        with pytest.raises(ValueError):observe(ext,a,query_group=10)
        assert not reads  # declared calibration group overlap preflight
        # Old G105 envelope omitted group and projection. Even exact reissue
        # of such an incomplete diagnostic cannot reach the native observer.
        producer=co.issue_contrastive_advisory
        def legacy(body,**kw):
            z=producer(body,**kw);d=decode(z.wire,8<<20);d.pop('query_group');d.pop('projection_binding');return replace(z,wire=encode(d))
        legacy_wire=legacy(b,**args).wire
        with monkeypatch.context()as mk:
            mk.setattr(co,'issue_contrastive_advisory',legacy)
            no=observe((b,args,legacy_wire),a);neutral(no)
            assert no.status=='contrastive_calibration_group_binding_missing'and no.native is None
        # Self-consistent caller altered calibration threshold cannot reissue
        # the independent third-group calibration proof.
        forged=replace(args['proof'],calibration=replace(args['proof'].calibration,threshold=1.))
        bad=observe(ext,a,proof=forged);assert bad.status=='contrastive_advisory_stale_or_altered'and bad.native is None
        # Same-value residual-only revision invalidates current calibration.
        obs=next(o for op,o in decode(b.dumps(),16<<20)['actions']if op=='write'and o['source']=='y:a9:0:0')
        b.write(encode(dict(obs,revision=1)),expected_prior=0)
        stale=issue_contrastive_advisory(b,**args);assert stale.status=='stale_or_unqualified_residual'
        y=observe(ext,a);assert y.status=='contrastive_advisory_stale_or_altered'and y.native is None
        y=observe((b,args,stale.wire),a);neutral(y);assert y.status=='contrastive_scope_refused'and y.native is None and y.model is None and not y.external_proofs


def test_stale_model_foreign_cold_malformed_and_partial_rank_withheld(monkeypatch):
    ext=current(seed=49031);b,args,wire=ext;a,refs=native_fixture();lease=a.view.compose(*refs);other,_=native_fixture();raw=b.dumps()
    clone=KnowledgeBody.loads(raw);foreign=KnowledgeBody.loads(encode(dict(decode(raw,16<<20),namespace='foreign-n49')))
    reads,frames,fw=instrument(monkeypatch)
    with a.open(lease,mode='C',record_dendrites=False):
        no=observe(ext,a);neutral(no);assert no.status=='native_mode_refused'and no.native.mode=='C'
    reads.clear();frames.clear()
    with a.open(lease,mode='observe',record_dendrites=False):
        # Equal restored external body requalifies its own actual current HKB
        # frames, not a reused operational source/native authority.
        x=observe((clone,args,wire),a);neutral(x);assert x.native is not None and x.external_source_calls==77 and all(o is clone for o,_,_ in reads)
        reads.clear();frames.clear();f=observe((foreign,args,wire),a)
        assert f.status=='contrastive_advisory_stale_or_altered'and f.native is None and f.external_source_calls==0 and not reads
        fw0=issue_contrastive_advisory(foreign,**args).wire;f=observe((foreign,args,fw0),a);assert f.status=='contrastive_scope_refused'and f.external_status=='foreign_namespace'and f.native is None
        x=observe(ext,other);assert x.status=='native_receiver_refused'and x.native is None
        reads.clear();frames.clear()
        with pytest.raises(ValueError):observe((b,args,b''),a)
        assert not reads
        forged=bytearray(wire);forged[20]^=1
        x=observe((b,args,bytes(forged)),a);assert x.status=='contrastive_advisory_stale_or_altered'and x.native is None and len(reads)==77
        # Actual held source revision removes one candidate facet. The model
        # support remains valid but partial rank cannot qualify native metadata.
        for op,o in decode(b.dumps(),16<<20)['actions']:
            if op=='write'and o['source']in ('y:yheld0:0:0','y:yheld0:0:1'):
                after=dict(o['after']);after.pop('hub');b.write(encode(dict(o,after=after,revision=1)),expected_prior=0)
        partial=issue_contrastive_advisory(b,**args);assert partial.status=='partial_numeric_ranking_only'
        x=observe((b,args,partial.wire),a);neutral(x);assert x.status=='contrastive_scope_partial'and x.model is not None and x.ranking.rows[0].status=='missing_candidate_facet'and x.native is None
        obs=next(o for op,o in decode(b.dumps(),16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
        b.write(encode(dict(obs,revision=1)),expected_prior=0)
        stale=issue_contrastive_advisory(b,**args);assert stale.status=='stale_or_unqualified_model'
        x=observe((b,args,stale.wire),a);assert x.status=='contrastive_scope_refused'and x.native is None and x.model is None and not x.external_proofs


def test_independent_current_proof_reference_validation_and_mutation_refusal(monkeypatch):
    ext=current(seed=49037);b,args,wire=ext;a,refs=native_fixture();lease=a.view.compose(*refs);stock=co.issue_contrastive_advisory;clone=KnowledgeBody.loads(b.dumps())
    # Adversarial producer-side malformed canonical table, not a source trust
    # bypass: exact adapter verification of actual declared role ref refuses.
    def swapped(body,**kw):
        z=stock(body,**kw);d=decode(z.wire,8<<20);d['model']['support_refs'][0].reverse()
        return replace(z,wire=encode(d))
    forged=swapped(b,**args).wire
    with a.open(lease,mode='observe',record_dendrites=False):
        with monkeypatch.context()as mk:
            mk.setattr(co,'issue_contrastive_advisory',swapped)
            with pytest.raises(ValueError,match='contrastive exact source role/scope reference mismatch'):observe((b,args,forged),a)
        def score_changed(body,**kw):
            z=stock(body,**kw);d=decode(z.wire,8<<20);d['ranking']['rows'][0]['distance']+=1e-12
            # Keep original binding and order deliberately; producer mutation
            # must fail independent rank binding check, not reach native.
            return replace(z,wire=encode(d))
        mutated=score_changed(b,**args).wire
        with monkeypatch.context()as mk:
            mk.setattr(co,'issue_contrastive_advisory',score_changed)
            with pytest.raises(ValueError,match='contrastive rank binding differs'):observe((b,args,mutated),a)
        def changed(body,**kw):
            z=stock(body,**kw);obs=next(o for op,o in decode(body.dumps(),16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
            body.write(encode(dict(obs,revision=1)),expected_prior=0);return z
        with monkeypatch.context()as mk:
            mk.setattr(co,'issue_contrastive_advisory',changed)
            with pytest.raises(ValueError,match='external source changed during contrastive advisory reissue'):observe(ext,a)
        meta=co._metadata
        def changed_meta(*args,**kw):
            x=meta(*args,**kw);obs=next(o for op,o in decode(clone.dumps(),16<<20)['actions']if op=='write'and o['source']=='y:a1:0:0')
            clone.write(encode(dict(obs,revision=1)),expected_prior=0);return x
        def unexpected_receiver(*a,**kw):raise AssertionError('stale proof reached native metadata')
        with monkeypatch.context()as mk:
            mk.setattr(co,'_metadata',changed_meta);mk.setattr(co,'_receiver',unexpected_receiver)
            with pytest.raises(ValueError,match='external source changed during contrastive proof validation'):observe((clone,args,wire),a)
        assert not port._SESSION.get().events and not port._SESSION.get().windows
