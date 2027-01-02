"""Opt-in stock CPU qualification of multi-source typed nested preflight.

Two actual stock observe acquisitions, real independently captured Event
objects and native pages, no checkpoint or manually constructed event. HKB
facts, laws, source association and current cut are explicit fixture only.
All nested admission/rejection checks must perform zero additional ticks.
"""
import importlib.util,os,sys,unittest,random
from hashlib import sha256
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch

@unittest.skipUnless(os.environ.get('GOA_RUN_STOCK_NATIVE')=='1','opt-in stock CPU runtime test; set GOA_RUN_STOCK_NATIVE=1')
class StockMultiSourceOptional(unittest.TestCase):
    def test_two_acquired_sources_nested_preflight_and_rejections(self):
        if importlib.util.find_spec('torch') is None:self.skipTest('PyTorch CPU runtime unavailable')
        import torch,numpy as np
        fixture_path=os.environ.get('GOA_STOCK_TEST_DIR')
        if fixture_path is None:
            fixture_path=next((str(p/'tests') for p in Path(__file__).resolve().parents if (p/'tests/test_v19_spiking_language.py').is_file()),None)
        if fixture_path is None or not (Path(fixture_path)/'test_v19_spiking_language.py').is_file():self.skipTest('stock tiny_core fixture not available in sparse checkout')
        if fixture_path not in sys.path:sys.path.insert(0,fixture_path)
        hkb_file=os.environ.get('HKB_CORE_FILE') or os.environ.get('GOA_HKB_CORE_PATH') or os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not hkb_file:self.skipTest('exact HKB U16 core required for fixture association')
        spec=importlib.util.spec_from_file_location('goa_stock_multi_hkb',hkb_file);hkb=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hkb;spec.loader.exec_module(hkb)
        from test_v19_spiking_language import tiny_core
        from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair
        from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,ROLES
        from ziwago.memory.native_knowledge_coordinates import CoordinateView
        from ziwago.memory.native_role_resonance import role_session
        from ziwago.memory import native_knowledge_port as port
        from ziwago.organism.trainer_handoff import data_sha256
        from ziwago.organism.native_slot_bundle import export_native_bundle
        from .nested_reasoning import NestedBudget,nested_reason
        from .nested_handoff import resolve_envelope,NestedNativeGuard,NativeDAGInput,DAGSource
        from .source_association import ExternalAssociationAdapter,AssociationRow,AssociationBatch
        from .live_cut_guard import FIXTURE
        from .goa_native import NativeBinding
        from .extraction import ExtractionBudget
        from .proofs import Query
        random.seed(20261206);np.random.seed(20261206);torch.manual_seed(20261206);torch.set_num_threads(1)
        core=tiny_core();bank=NativeKnowledgeCore(2,Layout(),capacity=2)
        view=CoordinateView(core,bank);metrics=[];captured=[];first_lease=None;first_cue=None
        # First known stock fixture lesson + disjoint source prompt; second
        # answer and IDs are arbitrary synthetic fixture, no semantic claim.
        lessons=(([1,3],[1,2,3,4,5,6,7]),([4,5],[6,7,2,3,4,1,5]))
        for i,(prompt,answer) in enumerate(lessons):
            v=sum((core.get_vec64(j) for j in prompt)).detach().cpu().numpy()
            if i==0:first_cue=tuple(float(x) for x in v)
            h=HarmonicCode.from_fields(bank.layout,tuple(v[s] for s in bank.layout.slices[:3]))
            start=int(core.chemistry.tick)
            with core.native_knowledge_session(bank,h,mode='observe',budget=2) as session:
                stats=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('diagnostic-fixture',prompt,answer,2.5)],wave_idx=i+1)
            updates=int(stats.get('spiking_token_updates',0));ticks=int(core.chemistry.tick)-start
            status=session.learn_observed(f'fixture-page-{i}') if updates else 'no_native_update'
            m=dict(lesson=i,status=status,ticks=ticks,updates=updates,events=len(session.events),eventful=sum(e.local_delivery and e.spikes>0 and e.mesh_tags>0 for a,e in session.events))
            self.assertLessEqual(ticks,128);self.assertEqual(core.chemistry.tick,core.moe_cortex.global_clock_tick)
            page=next((p for p in bank.pages if p.key==f'fixture-page-{i}'),None)
            if page is not None:
                actual=tuple(e for a,e in session.events if e.key==page.event)
                self.assertEqual(len(actual),1);acq,=actual
                self.assertGreater(acq.spikes,0);self.assertGreater(acq.mesh_tags,0);self.assertTrue(acq.local_delivery)
                self.assertEqual(acq.source,page.code.fingerprint);self.assertEqual(acq.source,h.fingerprint)
                captured.append((page,acq,session,h));m.update(acq_tick=acq.tick,zone=acq.zone,spikes=acq.spikes,mesh_tags=acq.mesh_tags)
                if i==0:first_lease=view.compose(*(view.address(page.key,r) for r in ROLES))
            metrics.append(m)
        print('GOA_STOCK_MULTISOURCE_ACQUISITION',metrics)
        self.assertEqual(len(captured),2,'two actual stock acquired pages required; no event manufacture/retry')
        self.assertEqual(len(bank.pages),2)
        p0,e0,s0,h0=captured[0];p1,e1,s1,h1=captured[1]
        self.assertIsNot(e0,e1);self.assertIsNot(s0,s1);self.assertNotEqual(e0.key,e1.key);self.assertNotEqual(e0.source,e1.source)
        self.assertNotEqual(p0.fingerprint,p1.fingerprint);self.assertLess(e0.tick,e1.tick)
        self.assertLess(first_lease.bank_revision,bank.revision) # real acquisition invalidated lease
        self.assertEqual(tuple(p.key for p in bank.pages),(p0.key,p1.key))
        core.configure_online_learning(enabled=False)
        snapshot=lambda:data_sha256(core.export_runtime_state())
        weights=lambda:data_sha256(export_native_bundle(core)['weights'])
        parent=snapshot();weight_pin=weights();bank_pin=bank.fingerprint();clock=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
        def unchanged():
            self.assertEqual(snapshot(),parent);self.assertEqual(weights(),weight_pin);self.assertEqual(bank.fingerprint(),bank_pin)
            self.assertEqual((core.chemistry.tick,core.moe_cortex.global_clock_tick),clock)
        # Two nested laws: inner h(a,b) <- p(a,b), outer t(a,c) <- h(a,b),q(b,c).
        # Independent simple fixture closure and law qualification; neither
        # source acquisition supplies a semantic guarantee for these labels.
        roles=tuple(hkb.Role(*r) for r in (('p','A','B'),('h','A','B'),('q','B','C'),('t','A','C')))
        world=hkb.Map({'a':'A','b':'B','c':'C'},roles,(hkb.Fact('f0','ctx','a','p','b','physical-fixture-group-0'),hkb.Fact('f1','ctx','b','q','c','physical-fixture-group-1')))
        laws=(hkb.Law('inner',('p',),'h',None,('fit-fixture-inner',)),hkb.Law('outer',('h','q'),'t',None,('fit-fixture-outer',)))
        nb=NestedBudget();eb=ExtractionBudget(max_work_units=50000,max_lookups=100,max_role_checks=100,max_rows=100,max_nodes=100,max_edges=100,max_roles=32)
        nr=nested_reason(world,Query('a','t'),laws,owner='fixture-owner',context='ctx',expected_generation=world.version,expected_scope_version=world.scope_versions['ctx'],budget=nb)
        def endpoints(w):
            inner=tuple(f.obj for f in w.lookup('ctx','a','p'))
            outer=tuple(f.obj for b in inner for f in w.lookup('ctx',b,'q'))
            return inner,outer
        def complete(w,r,l):return w is world and l==laws and endpoints(w)==(('b',),('c',)) and tuple(v.object for v in r.values)==('c',)
        def qualify(w,l,n,r):
            inner,outer=endpoints(w)
            return w is world and ((l==laws[0] and (n.claim.subject,n.claim.predicate,n.claim.object)==('a','h',inner[0])) or (l==laws[1] and (n.claim.subject,n.claim.predicate,n.claim.object)==('a','t',outer[0])))
        kw=dict(cue64=first_cue,replay_budget=nb,verification_budget=eb,qualify_complete=complete,qualify_law=qualify)
        env=resolve_envelope(world,nr,laws,**kw)
        self.assertEqual(env.status,'conditional_derived');self.assertEqual([l.fact.id for l in env.leaves],['f0','f1'])
        self.assertEqual([l.law for l in env.laws],['inner','outer']);self.assertEqual(len(env.input64),512)
        def deny_tick(*args,**kwargs):raise AssertionError('multi-source preflight attempted a physical tick')
        with patch.object(type(core.life),'tick',deny_tick):
            items=[];rows=[]
            for i,(leaf,(page,event,session,h)) in enumerate(zip(env.leaves,captured)):
                lease=view.compose(*(view.address(page.key,r) for r in ROLES))
                with role_session(core,bank,view=view,lease=lease,mode='CB',budget=2,record_dendrites=False):
                    with port.knowledge_window(core,core.get_vec64(lessons[i][0][0]),0) as pending:plan=pending.plan
                self.assertIn(page.zone,plan.zones)
                bind=NativeBinding(leaf.fact,page.key,page.revision,page.fingerprint,page.event,page.zone,tuple((r,0) for r in ROLES),plan.weights[plan.zones.index(page.zone)])
                item=NativeDAGInput(leaf.node,leaf.ordinal,bind,lease,plan)
                addresses=tuple((a.key,a.role,a.revision,a.page_sha,a.event,a.field_sha) for a in lease.addresses)
                ref=DAGSource(leaf.fact.id,leaf.independence_group,sha256(f'fixture-association-{i}'.encode()).hexdigest(),lease.h.fingerprint,addresses,plan.zones,plan.weights,plan.energy,lease.lineage,lease.context_epoch)
                row=AssociationRow(leaf.node,leaf.ordinal,leaf.fact,ref,event,sha256(f'fixture-observed-event-{i}'.encode()).hexdigest())
                items.append(item);rows.append(row)
            items=tuple(items);rows=tuple(rows);authority=object();incarnation=object();tick=clock[0]
            batch=AssociationBatch(FIXTURE,authority,incarnation,world,core,bank,1,tick,tick,bank.revision,env.snapshot,env.seal,env.law_digest,rows)
            def auth(b,r,p):
                # Explicit fixture association backed by distinct actual stock
                # session Event object identities, not matching names/cosine.
                for row,(page,event,session,h) in zip(rows,captured):
                    if (r.fact==row.fact and r.native.receipt_sha==row.native.receipt_sha and
                            r.observed_event_receipt==row.observed_event_receipt and p is page and
                            r.acquisition_event is event and any(e is event for a,e in session.events)):
                        return True
                return False
            def attempt(offered=batch,inputs=items,authenticate=auth):
                assoc=ExternalAssociationAdapter(read_batch=lambda:offered,authenticate_acquisition=authenticate,authority=authority,clock=incarnation,owner=core,bank=bank,allow_fixture=True)
                guard=NestedNativeGuard(capture_current=assoc.bind_capture(world,env,inputs),authority=authority,clock=incarnation,owner=core,bank=bank,view=view,allow_fixture=True)
                return guard.consume(guard.issue(world,nr,laws,inputs,**kw))
            joined=attempt();self.assertFalse(joined.execution_permitted);self.assertEqual(len(joined.steps),2)
            self.assertEqual([s.leaf.fact.id for s in joined.steps],['f0','f1'])
            for step,(page,event,session,h) in zip(joined.steps,captured):
                self.assertEqual(tuple(r.kind for r in step.routes),ROLES)
                self.assertTrue(all((r.page_key,r.page_event,r.page_sha)==(page.key,event.key,page.fingerprint) for r in step.routes))
                self.assertEqual(step.source.activation_source,event.source)
            unchanged()
            # Negative controls deliberately retain real captured Event values;
            # changing mapping/order never creates a new physical Event.
            i0,i1=items;r0,r1=rows
            with self.assertRaises(ValueError):view.validate(first_lease,owner=core,bank=bank)
            unchanged()
            controls=(
                ('missing-leaf',replace(batch,rows=rows[:1]),items),
                ('row-order',replace(batch,rows=rows[::-1]),items),
                ('input-order',batch,items[::-1]),
                ('source-ref-swap',replace(batch,rows=(replace(r0,native=r1.native),r1)),items),
                ('event-swap',replace(batch,rows=(replace(r0,acquisition_event=r1.acquisition_event),replace(r1,acquisition_event=r0.acquisition_event))),items),
                ('cross-event-replay',replace(batch,rows=(r0,replace(r1,acquisition_event=r0.acquisition_event))),items),
                ('observer-receipt-replay',replace(batch,rows=(r0,replace(r1,observed_event_receipt=r0.observed_event_receipt))),items),
                ('source-receipt-replay',replace(batch,rows=(r0,replace(r1,native=replace(r1.native,receipt_sha=r0.native.receipt_sha)))),items),
                ('lease-swap',batch,(replace(i0,lease=i1.lease),i1)),
                ('real-stale-lease-before-second-acquisition',batch,(replace(i0,lease=first_lease),i1)),
                ('wrong-page-revision',batch,(replace(i0,binding=replace(i0.binding,page_revision=i0.binding.page_revision+1)),i1)),
                ('stale-bank-revision',replace(batch,bank_revision=first_lease.bank_revision),items),
                ('role-permutation',replace(batch,rows=(replace(r0,native=replace(r0.native,addresses=r0.native.addresses[::-1])),r1)),items),
                ('foreign-law',replace(batch,law_digest='f'*64),items),
                ('foreign-group',replace(batch,rows=(replace(r0,native=replace(r0.native,group=r1.native.group)),r1)),items),
            )
            expected_errors=(
                'external association cut/Map/law catalog mismatch',
                'source association missing/permuted/foreign leaf',
                'source association missing/permuted/foreign leaf',
                'external source incorrectly bound',
                'no matching eligible current acquired Page/local Event receipt',
                'physical source/association replay',
                'physical source/association replay',
                'physical source/association replay',
                'foreign or stale supplied lease association',
                'foreign or stale supplied lease association',
                'no matching eligible current acquired Page/local Event receipt',
                'external association cut/Map/law catalog mismatch',
                'foreign or stale supplied lease association',
                'external association cut/Map/law catalog mismatch',
                'external source incorrectly bound',
            )
            for (name,offered,inputs),error in zip(controls,expected_errors):
                with self.subTest(control=name):
                    with self.assertRaisesRegex(ValueError,error):attempt(offered,inputs)
                    unchanged()
            with self.assertRaisesRegex(ValueError,'independent acquired-source/event authority refused'):attempt(authenticate=lambda *a:False)
            unchanged()
        print('GOA_STOCK_MULTISOURCE_PREFLIGHT',dict(acquired=len(captured),attempted=len(lessons),ticks=clock[0],source_events_distinct=True,logical_nodes=len(env.nodes),law_applications=len(env.laws),leaf_receipts=len(env.leaves),role_lanes=sum(len(s.routes) for s in joined.steps),negative_controls=len(controls)+2,preflight_ticks=0,state_unchanged=True,fixture_only=True,execution_permitted=False))
