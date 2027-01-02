"""Actual source/current replay plus actual registered receiver metadata."""
from dataclasses import replace
from types import SimpleNamespace
import struct
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from ..goa_orange_integration.test_current_contrastive_atlas import fixture
from ..goa_orange_integration.current_contrastive_atlas import fit_current_contrastive,rank_current_contrastive
from ..goa_orange_integration.progressive_directed_advisory import issue_progressive_directed_advisory,verify_progressive_directed_advisory
from ..goa_orange_integration_review.test_prepared_geometry_batch import instrument
from ..goa_orange_native.test_role_bridge import fixture as native_fixture
from .test_observer import external as g94_external,call as g94_call
from .test_contrastive_observer import actual
from . import progressive_directed_observer as co
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

def current(seed=52021):
    b,s,F,C,x,y,p=fixture(seed=seed)
    model=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C,mode='cross_diagonal',regs=(.01,)).proof
    args=dict(proof=model,query=x[0],candidates=y[:4],budget_bits=2*4*2*8)
    return b,args,issue_progressive_directed_advisory(b,**args).wire

def observe(ext,a,**kw):
    b,args,wire=ext
    return co.inspect_current_progressive_observer(b,**(args|kw),wire=wire,receiver=a)

def neutral(x):
    assert not x.execution_permitted and not x.actual_native_admission and not x.source_authenticated and not x.source_association_verified
    assert not x.old_skill_current_positive and not x.factual_match_verified and x.native_role_lease is None
    assert x.physical_ticks_added==x.readout_changes==0
    assert any('C1_original_selected' in v for v in x.missing)and any('E1_independently_current_distinct_old_skill' in v for v in x.missing)
    if x.native is not None:
        assert x.native.physical_clock_incarnation is None and x.native.physical_resonance_tick is None and not x.native.source_association_verified
    if x.ranking is not None:assert not x.ranking.factual_match_verified and not x.ranking.execution_permitted

def test_stock_fresh_flat_round_step_exact_hkb_source_and_c_and_native_metadata(monkeypatch):
    ext=current();b,args,wire=ext;raw=b.dumps();old=g94_external();reads,frames,fw=instrument(monkeypatch)
    with actual(52011)as(q,a,h,other,weight_sha):
        stock=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
        for source in (h,other):
            with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False)as published:
                for engine in ('round','step'):
                    kw=args|dict(engine=engine);w=issue_progressive_directed_advisory(b,**kw).wire
                    reads.clear();frames.clear();x=observe((b,kw,w),a);neutral(x)
                    assert x.status=='source_only_or_unaddressed_observer'and x.external_status=='numeric_progressive_ranking_only'
                    assert x.native.native_c_fingerprint==source.fingerprint and x.native==g94_call(old,a).native
                    ours=[(o,p,f)for o,p,f in reads if o is b]
                    assert x.external_source_calls==len(ours)==77 and x.external_source_bytes==sum(len(p)+len(fw(f))for _,p,f in ours)
                    assert len(x.external_proofs)==77 and len(x.model.support_refs)==36
                    exact=rank_current_contrastive(b,**{k:v for k,v in args.items()if k!='budget_bits'})
                    assert all(a.lower<=z.distance<=a.upper for a,z in zip(x.ranking.rows,exact.rows))
                    if x.ranking.numeric_winner:assert x.ranking.numeric_winner==exact.numeric_order[0]
                    assert x.ranking.numeric_inventory==tuple(z.anchor for z in args['candidates'])
                    assert not x.native.role_records and x.native.zap is None and not port._SESSION.get().events and not port._SESSION.get().windows
            assert published==[]
        assert stock==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and raw==b.dumps()

def test_actual_acquired_component_metadata_and_policy_inventory_changes():
    b,args,wire=current(52023);a,refs=native_fixture();lease=a.view.compose(*refs);old=g94_external();torch=pytest.importorskip('torch')
    a.owner.chemistry=SimpleNamespace(tick=40,zone_atp=torch.tensor([.9,.05]),zone_ado=torch.zeros(2),phase='awake',s=SimpleNamespace(ach=.1,ne=.1,da=.1,ht=.1));bank=a.bank.fingerprint()
    with a.open(lease,mode='observe',budget=2,record_dendrites=False):
        with port.knowledge_window(a.owner,torch.ones((1,64)),0)as w:
            x=observe((b,args,wire),a);neutral(x)
            assert x.status=='native_observe_metadata_only'and x.native==g94_call(old,a).native
            assert len(x.native.role_records)==3 and x.native.zap is not None and x.native.zap.deferred_roles==('relation',)
            for policy in (dict(engine='step'),dict(policy='fixed_query'),dict(round_width=1),dict(max_depth=8),dict(stop_when_certified=False),
                dict(budget_bits=0),dict(max_reads=100),dict(candidates=tuple(reversed(args['candidates'])))):
                bad=observe((b,args,wire),a,**policy);assert bad.status=='progressive_advisory_stale_or_altered'and bad.native is None
            for engine in ('round','step'):
                for policy in ('adaptive','fixed_uniform','fixed_query'):
                    kw=args|dict(engine=engine,policy=policy,budget_bits=17,round_width=3,max_depth=2,stop_when_certified=False)
                    fw=issue_progressive_directed_advisory(b,**kw).wire;z=observe((b,kw,fw),a);neutral(z)
                    assert z.native==x.native and z.ranking.logical_bits==16 and z.ranking.evaluations>=z.ranking.rounds
            assert not w.delivered and not w.frame_rows
        assert not port._SESSION.get().events and not port._SESSION.get().windows
    assert a.owner.chemistry.tick==40 and a.bank.fingerprint()==bank

def test_current_cold_foreign_revision_partial_refused_zero_and_incomplete_masks(monkeypatch):
    b,args,wire=current(52031);raw=b.dumps();a,refs=native_fixture();lease=a.view.compose(*refs);foreign=KnowledgeBody.loads(encode(dict(decode(raw,16<<20),namespace='foreign-n52')));cold=KnowledgeBody.loads(raw)
    reads,frames,fw=instrument(monkeypatch)
    with a.open(lease,mode='observe',record_dendrites=False):
        x=observe((cold,args,wire),a);neutral(x);assert x.native is not None and len(reads)==77 and all(o is cold for o,_,_ in reads)
        reads.clear()
        no=observe((foreign,args,wire),a);assert no.native is None and not reads and no.external_source_calls==0
        refused=issue_progressive_directed_advisory(foreign,**args);assert observe((foreign,args,refused.wire),a).status=='progressive_scope_refused'
        with pytest.raises(ValueError):observe((b,args,b''),a)
        assert not reads
        bad=bytearray(wire);bad[20]^=1;assert observe((b,args,bytes(bad)),a).native is None
        zero=args|dict(budget_bits=0)
        x=observe((b,zero,issue_progressive_directed_advisory(b,**zero).wire),a);neutral(x)
        assert x.native is not None and x.ranking.logical_bits==x.ranking.rounds==0 and x.ranking.evaluations==4 and all(z.known_facets==(True,True)for z in x.ranking.rows)
        revs=[o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']in ('y:yheld0:0:0','y:yheld0:0:1')]
        for o in revs:
            after=dict(o['after']);after.pop('hub');b.write(encode(dict(o,revision=1,after=after)),expected_prior=0)
        z=observe((b,zero,issue_progressive_directed_advisory(b,**zero).wire),a)
        assert z.status=='progressive_scope_partial'and z.native is None and z.ranking.rows[0].known_facets==(True,False)and z.ranking.rows[0].depths==(0,0)
        changed=issue_progressive_directed_advisory(b,**args)
        x=observe((b,args,changed.wire),a);neutral(x)
        assert x.status=='progressive_scope_partial'and x.native is None and x.ranking.rows[0].depths[1]==0
        assert verify_progressive_directed_advisory(b,**args,wire=wire)is None
        # Refused candidate stays possible; remaining trace indices are dense
        # numeric inventory, not original candidate indexes.
        alt=(replace(args['candidates'][0],identity='not-the-current-identity'),*args['candidates'][1:])
        ar=args|dict(candidates=alt);aw=issue_progressive_directed_advisory(b,**ar).wire;z=observe((b,ar,aw),a)
        assert z.status=='progressive_scope_partial'and z.ranking.numeric_winner is None and alt[0].anchor in z.ranking.possible and z.ranking.rows[0].lower is None
        assert z.ranking.numeric_inventory==tuple(v.anchor for v in alt[1:])
        obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
        b.write(encode(dict(obs,revision=1)),expected_prior=0)
        st=issue_progressive_directed_advisory(b,**args);z=observe((b,args,st.wire),a);assert z.status=='progressive_scope_refused'and z.model is None and not z.external_proofs
        cap=args|dict(max_reads=1);cw=issue_progressive_directed_advisory(b,**cap).wire;reads.clear();z=observe((b,cap,cw),a);assert not reads and z.status=='progressive_scope_refused'

def test_independent_trace_and_binding_tamper_and_mutation(monkeypatch):
    ext=current(52037);b,args,wire=ext;a,refs=native_fixture();lease=a.view.compose(*refs);stock=co.issue_progressive_directed_advisory
    with a.open(lease,mode='observe',record_dendrites=False):
        def changed(mut):
            def f(body,**kw):
                z=stock(body,**kw);d=decode(z.wire,8<<20);mut(d);return replace(z,wire=encode(d))
            return f
        def child(d):
            t=bytearray.fromhex(d['ranking']['refinement_records']);assert t;t[-1]^=1;d['ranking']['refinement_records']=t.hex()
        def bad_width(d):
            t=bytearray.fromhex(d['ranking']['refinement_records']);t[:2]=struct.pack('!H',9);d['ranking']['refinement_records']=t.hex()
        for mut in (lambda d:d['model']['support_refs'][0].reverse(),lambda d:d['ranking']['rows'][0].__setitem__('cell','00'),lambda d:d['policy'].__setitem__('round_width',2),
            lambda d:d['ranking']['numeric_inventory'].reverse(),lambda d:d['ranking'].__setitem__('evaluations',999),lambda d:d['ranking'].__setitem__('rounds',999),
            lambda d:d['ranking'].__setitem__('possible',[]),lambda d:d['ranking']['rows'][0].__setitem__('lower',d['ranking']['rows'][0]['lower']+1e-12),child,bad_width):
            fake=changed(mut);fw=fake(b,**args).wire
            with monkeypatch.context()as mk:
                mk.setattr(co,'issue_progressive_directed_advisory',fake)
                with pytest.raises(ValueError):observe((b,args,fw),a)
        zero=args|dict(budget_bits=0)
        fake=changed(lambda d:d['ranking']['rows'][0].__setitem__('known_facets',[True,False]));fw=fake(b,**zero).wire
        with monkeypatch.context()as mk:
            mk.setattr(co,'issue_progressive_directed_advisory',fake)
            with pytest.raises(ValueError,match='rank binding differs'):observe((b,zero,fw),a)
        obs=next(o for op,o in decode(b.dumps(),16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
        def mutate(body,**kw):
            z=stock(body,**kw);body.write(encode(dict(obs,revision=1)),expected_prior=0);return z
        with monkeypatch.context()as mk:
            mk.setattr(co,'issue_progressive_directed_advisory',mutate)
            with pytest.raises(ValueError,match='external source changed'):observe(ext,a)

def test_replay_exact_independent_malformed_and_bounds():
    # Held candidate indices compressed by explicit numeric inventory.
    r=struct.pack('!HHHHH',2,0b0000000000000001,0b0000000100000111,1,0b0000000000000010)
    args=dict(engine='round',round_width=2,max_depth=2,budget_bits=6,known=((True,False),(False,True)))
    d,c,b,k,e=co._replay(r,('a','c'),**args)
    assert (d,c,b,k,e)==(((2,0),(0,1)),((6,0),(0,3)),6,2,5)
    step=struct.pack('!HBBBHBBBHBBB',0,0,1,1,1,1,1,3,0,0,2,2)
    assert co._replay(step,('a','c'),**(args|dict(engine='step')))==(d,c,b,3,5)
    for bad in (r[:-1],struct.pack('!HHH',2,1,2),struct.pack('!HH',1,4),struct.pack('!HH',1,0xffff),struct.pack('!H',0)):
        with pytest.raises(ValueError):co._replay(bad,('a','c'),**args)
    for override in (dict(budget_bits=4),dict(round_width=1),dict(max_depth=1)):
        with pytest.raises(ValueError):co._replay(r,('a','c'),**(args|override))
    for bad in (step[:-1],struct.pack('!HBBB',0,0,2,3),struct.pack('!HBBB',0,0,1,4)):
        with pytest.raises(ValueError):co._replay(bad,('a','c'),**(args|dict(engine='step')))

def test_current_all_refused_inventory_and_equal_value_revision(monkeypatch):
    ext=current(52039);b,args,wire=ext;a,refs=native_fixture();lease=a.view.compose(*refs)
    orig=decode(wire,8<<20)['ranking'];raw=b.dumps()
    with a.open(lease,mode='observe',record_dendrites=False):
        obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:yheld0:0:0')
        b.write(encode(dict(obs,revision=1)),expected_prior=0)
        changed=issue_progressive_directed_advisory(b,**args);now=decode(changed.wire,8<<20)['ranking']
        assert changed.wire!=wire and orig['binding']!=now['binding'] and orig['refinement_records']==now['refinement_records']
        assert observe(ext,a).native is None and observe((b,args,changed.wire),a).native is not None
        alt=tuple(replace(r,identity='not-the-current-identity')for r in args['candidates']);ar=args|dict(candidates=alt)
        z=observe((b,ar,issue_progressive_directed_advisory(b,**ar).wire),a);neutral(z)
        assert z.status=='progressive_scope_partial'and not z.ranking.numeric_inventory and z.ranking.numeric_winner is None and z.native is None
        assert z.ranking.rounds==z.ranking.evaluations==z.ranking.logical_bits==z.ranking.cell_wire_bytes==z.ranking.trace_bytes==0
        assert z.ranking.possible==tuple(r.anchor for r in alt)
        stock=co._receiver
        def mutated(receiver):
            x=stock(receiver);b.write(encode(dict(obs,revision=2)),expected_prior=1);return x
        monkeypatch.setattr(co,'_receiver',mutated)
        with pytest.raises(ValueError,match='external source changed during progressive observer preflight'):observe((b,args,changed.wire),a)
