"""Actual source reissue, mathematical/policy bindings and zero-window stock metadata."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from ..goa_orange_integration.test_current_contrastive_atlas import fixture
from ..goa_orange_integration.current_contrastive_atlas import fit_current_contrastive,rank_current_contrastive
from ..goa_orange_integration.directed_cell_advisory import issue_directed_cell_advisory,verify_directed_cell_advisory
from ..goa_orange_integration_review.test_prepared_geometry_batch import instrument
from ..goa_orange_native.test_role_bridge import fixture as native_fixture
from .test_observer import external as g94_external,call as g94_call
from .test_contrastive_observer import actual
from . import directed_cell_observer as co
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

def current(seed=51021):
    b,s,F,C,x,y,p=fixture(seed=seed)
    model=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C,mode='cross_diagonal',regs=(.01,)).proof
    args=dict(proof=model,query=x[0],candidates=y[:4],depths=((8,8),)*4)
    return b,args,issue_directed_cell_advisory(b,**args).wire

def observe(ext,a,**kw):
    b,args,wire=ext
    return co.inspect_current_directed_cell_observer(b,**(args|kw),wire=wire,receiver=a)

def neutral(x):
    assert not x.execution_permitted and not x.actual_native_admission and not x.source_authenticated and not x.source_association_verified
    assert not x.old_skill_current_positive and not x.factual_match_verified and x.native_role_lease is None
    assert x.physical_ticks_added==x.readout_changes==0
    assert any('C1_original_selected' in v for v in x.missing)and any('E1_independently_current_distinct_old_skill' in v for v in x.missing)
    if x.native is not None:
        assert x.native.physical_clock_incarnation is None and x.native.physical_resonance_tick is None and not x.native.source_association_verified
    if x.ranking is not None:assert not x.ranking.factual_match_verified and not x.ranking.execution_permitted

def test_actual_fresh_flat_two_external_context_independent_stock_c_and_reads(monkeypatch):
    ext=current();b,args,wire=ext;raw=b.dumps();old=g94_external();reads,frames,fw=instrument(monkeypatch)
    with actual(51011)as(q,a,h,other,weight_sha):
        stock=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
        for source in (h,other):
            with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False)as published:
                reads.clear();frames.clear();x=observe(ext,a);neutral(x)
                assert x.status=='source_only_or_unaddressed_observer'and x.external_status=='numeric_cell_ranking_only'
                assert x.native.native_c_fingerprint==source.fingerprint and x.native==g94_call(old,a).native
                # G94 reads a different HKB, so count own body only.
                ours=[(o,p,f)for o,p,f in reads if o is b]
                assert x.external_source_calls==len(ours)==77 and x.external_source_bytes==sum(len(p)+len(fw(f))for _,p,f in ours)
                assert len(x.external_proofs)==77 and len(x.model.support_refs)==36
                assert not x.native.role_records and x.native.zap is None and not port._SESSION.get().events and not port._SESSION.get().windows
                exact=rank_current_contrastive(b,**{k:v for k,v in args.items()if k!='depths'})
                assert all(a.lower<=z.distance<=a.upper for a,z in zip(x.ranking.rows,exact.rows))
                if x.ranking.numeric_winner:assert x.ranking.numeric_winner==exact.numeric_order[0]
            assert published==[]
        assert stock==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and raw==b.dumps()

def test_acquired_component_c_zap_roles_exact_and_policy_changes(monkeypatch):
    b,args,wire=current(51023);a,refs=native_fixture();lease=a.view.compose(*refs);old=g94_external();torch=pytest.importorskip('torch')
    a.owner.chemistry=SimpleNamespace(tick=40,zone_atp=torch.tensor([.9,.05]),zone_ado=torch.zeros(2),phase='awake',s=SimpleNamespace(ach=.1,ne=.1,da=.1,ht=.1));bank=a.bank.fingerprint()
    with a.open(lease,mode='observe',budget=2,record_dendrites=False):
        with port.knowledge_window(a.owner,torch.ones((1,64)),0)as w:
            x=observe((b,args,wire),a);neutral(x)
            assert x.status=='native_observe_metadata_only'and x.native==g94_call(old,a).native
            assert len(x.native.role_records)==3 and x.native.zap is not None and x.native.zap.deferred_roles==('relation',)
            for policy in (dict(engine='rational'),dict(depths=((9,9),)*4),dict(exact_anchors=(args['candidates'][0].anchor,)),dict(max_reads=100),dict(candidates=tuple(reversed(args['candidates'])))):
                bad=observe((b,args,wire),a,**policy);assert bad.status=='directed_advisory_stale_or_altered'and bad.native is None
            ex=args|dict(exact_anchors=tuple(z.anchor for z in args['candidates']))
            exw=issue_directed_cell_advisory(b,**ex).wire;out=observe((b,ex,exw),a);neutral(out)
            assert out.native==x.native and out.ranking.exact_local_scores==4 and all(z.lower==z.upper==z.exact_score for z in out.ranking.rows)
            assert not w.delivered and not w.frame_rows
        assert not port._SESSION.get().events and not port._SESSION.get().windows
    assert a.owner.chemistry.tick==40 and a.bank.fingerprint()==bank

def test_cold_foreign_revision_partial_refused_and_malformed(monkeypatch):
    b,args,wire=current(51031);raw=b.dumps();a,refs=native_fixture();lease=a.view.compose(*refs);foreign=KnowledgeBody.loads(encode(dict(decode(raw,16<<20),namespace='foreign-n51')));cold=KnowledgeBody.loads(raw)
    reads,frames,fw=instrument(monkeypatch)
    with a.open(lease,mode='observe',record_dendrites=False):
        x=observe((cold,args,wire),a);neutral(x);assert x.native is not None and len(reads)==77 and all(o is cold for o,_,_ in reads)
        reads.clear()
        no=observe((foreign,args,wire),a);assert no.native is None and not reads and no.external_source_calls==0
        refused=issue_directed_cell_advisory(foreign,**args);assert observe((foreign,args,refused.wire),a).status=='directed_scope_refused'
        with pytest.raises(ValueError):observe((b,args,b''),a)
        assert not reads
        bad=bytearray(wire);bad[20]^=1;assert observe((b,args,bytes(bad)),a).native is None
        revs=[o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']in ('y:yheld0:0:0','y:yheld0:0:1')]
        for o in revs:
            after=dict(o['after']);after.pop('hub');b.write(encode(dict(o,revision=1,after=after)),expected_prior=0)
        changed=issue_directed_cell_advisory(b,**args)
        x=observe((b,args,changed.wire),a);neutral(x)
        assert x.status=='directed_scope_partial'and x.native is None and x.ranking.rows[0].depths==(8,0)and x.ranking.rows[0].known_facets==(True,False)
        assert verify_directed_cell_advisory(b,**args,wire=wire)is None
        # A non-existent candidate expectation is refused, not dropped from possible inventory.
        alt=(replace(args['candidates'][0],identity='not-the-current-identity'),*args['candidates'][1:])
        ar=args|dict(candidates=alt);aw=issue_directed_cell_advisory(b,**ar).wire;z=observe((b,ar,aw),a)
        assert z.status=='directed_scope_partial'and z.ranking.numeric_winner is None and alt[0].anchor in z.ranking.possible and z.ranking.rows[0].lower is None
        obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
        b.write(encode(dict(obs,revision=1)),expected_prior=0)
        st=issue_directed_cell_advisory(b,**args);z=observe((b,args,st.wire),a);assert z.status=='directed_scope_refused'and z.model is None and not z.external_proofs
        cap=args|dict(max_reads=1);cw=issue_directed_cell_advisory(b,**cap).wire;reads.clear();z=observe((b,cap,cw),a);assert not reads and z.status=='directed_scope_refused'

def test_independent_proof_cell_policy_binding_and_current_mutation(monkeypatch):
    ext=current(51037);b,args,wire=ext;a,refs=native_fixture();lease=a.view.compose(*refs);stock=co.issue_directed_cell_advisory
    with a.open(lease,mode='observe',record_dendrites=False):
        def changed(mut):
            def f(body,**kw):
                z=stock(body,**kw);d=decode(z.wire,8<<20);mut(d);return replace(z,wire=encode(d))
            return f
        for mut in (lambda d:d['model']['support_refs'][0].reverse(),lambda d:d['ranking']['rows'][0].__setitem__('cell','00'),lambda d:d['policy'].__setitem__('engine','rational'),lambda d:d['ranking'].__setitem__('possible',[]),lambda d:d['ranking']['rows'][0].__setitem__('known_facets',[False,True]),lambda d:d['ranking']['rows'][0].__setitem__('lower',d['ranking']['rows'][0]['lower']+1e-12)):
            fake=changed(mut);fw=fake(b,**args).wire
            with monkeypatch.context()as mk:
                mk.setattr(co,'issue_directed_cell_advisory',fake)
                with pytest.raises(ValueError):observe((b,args,fw),a)
        obs=next(o for op,o in decode(b.dumps(),16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
        def mutate(body,**kw):
            z=stock(body,**kw);body.write(encode(dict(obs,revision=1)),expected_prior=0);return z
        with monkeypatch.context()as mk:
            mk.setattr(co,'issue_directed_cell_advisory',mutate)
            with pytest.raises(ValueError,match='external source changed'):observe(ext,a)

def test_current_distinct_coarse_zero_and_missing_known_mask(monkeypatch):
    b,args,wire=current(51039);a,refs=native_fixture();lease=a.view.compose(*refs)
    zero=args|dict(depths=((0,0),)*4)
    exact=zero|dict(exact_anchors=tuple(z.anchor for z in args['candidates']))
    with a.open(lease,mode='observe',record_dendrites=False):
        z=observe((b,zero,issue_directed_cell_advisory(b,**zero).wire),a);neutral(z)
        assert z.native is not None and z.ranking.logical_bits==0 and all(r.known_facets==(True,True)for r in z.ranking.rows)
        stock=co.issue_directed_cell_advisory
        def mask_changed(body,**kw):
            out=stock(body,**kw);d=decode(out.wire,8<<20)
            d['ranking']['rows'][0]['known_facets'][1]=False # depth stays 0
            return replace(out,wire=encode(d))
        fake=mask_changed(b,**zero)
        with monkeypatch.context()as mk:
            mk.setattr(co,'issue_directed_cell_advisory',mask_changed)
            with pytest.raises(ValueError,match='rank binding differs'):observe((b,zero,fake.wire),a)
        x=observe((b,exact,issue_directed_cell_advisory(b,**exact).wire),a);neutral(x)
        assert x.native is not None and x.ranking.exact_local_scores==4
        obs=next(o for op,o in decode(b.dumps(),16<<20)['actions']if op=='write'and o['source']=='y:yheld0:0:0')
        actual_receiver=co._receiver
        def changed(receiver):
            z=actual_receiver(receiver);b.write(encode(dict(obs,revision=1)),expected_prior=0);return z
        monkeypatch.setattr(co,'_receiver',changed)
        with pytest.raises(ValueError,match='external source changed during directed observer preflight'):observe((b,args,wire),a)
        monkeypatch.setattr(co,'_receiver',actual_receiver)
        for source in ('y:yheld0:0:0','y:yheld0:0:1'):
            obs=next(o for op,o in reversed(decode(b.dumps(),16<<20)['actions'])if op=='write'and o['source']==source)
            after=dict(obs['after']);after.pop('hub');b.write(encode(dict(obs,revision=obs['revision']+1,after=after)),expected_prior=obs['revision'])
        z=observe((b,zero,issue_directed_cell_advisory(b,**zero).wire),a)
        assert z.status=='directed_scope_partial'and z.native is None and z.ranking.rows[0].depths==(0,0)and z.ranking.rows[0].known_facets==(True,False)
        assert z.ranking.rows[1].depths==(0,0)and z.ranking.rows[1].known_facets==(True,True)
