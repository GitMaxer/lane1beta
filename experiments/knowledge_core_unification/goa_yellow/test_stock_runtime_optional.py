"""Opt-in stock CPU native fixture: real Event/Page/role receipt, no model files.

Uses existing tiny_core() (in-memory random weights and stand-in vocabulary),
real stock training/observe / role-session read; never creates Event values.
The HKB fact-to-page association and owner cut are explicitly *fixture* only.
This measures native contract consistency, not learned semantic usefulness.
"""
import importlib.util,os,sys,unittest,random
from hashlib import sha256
from pathlib import Path


@unittest.skipUnless(os.environ.get('GOA_RUN_STOCK_NATIVE')=='1','opt-in stock CPU runtime test; set GOA_RUN_STOCK_NATIVE=1')
class StockRuntimeOptional(unittest.TestCase):
    def test_existing_stock_fixture_acquisition_and_role_receipts(self):
        if importlib.util.find_spec('torch') is None:self.skipTest('PyTorch CPU runtime unavailable')
        import torch,numpy as np
        # Repository fixture module, not a copied implementation or checkpoint.
        fixture_path=os.environ.get('GOA_STOCK_TEST_DIR')
        if fixture_path is None:
            roots=[p/'tests' for p in Path(__file__).resolve().parents]
            fixture_path=next((str(p) for p in roots if (p/'test_v19_spiking_language.py').is_file()),None)
        if fixture_path is None:self.skipTest('repository tiny_core fixture not available in sparse checkout')
        if not (Path(fixture_path)/'test_v19_spiking_language.py').is_file():self.skipTest('repository tiny_core fixture path absent')
        if fixture_path not in sys.path:sys.path.insert(0,fixture_path)
        hkb_file=os.environ.get('HKB_CORE_FILE') or os.environ.get('GOA_HKB_CORE_PATH') or os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not hkb_file:self.skipTest('exact HKB U16 core required for detached fixture association')
        spec=importlib.util.spec_from_file_location('goa_stock_fixture_hkb',hkb_file);hkb=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hkb;spec.loader.exec_module(hkb)
        from test_v19_spiking_language import tiny_core
        from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair
        from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,ROLES,digest
        from ziwago.memory.native_knowledge_coordinates import CoordinateView
        from ziwago.memory.native_role_resonance import role_session
        from ziwago.memory import native_knowledge_port as port
        from .nested_reasoning import NestedBudget,nested_reason
        from .nested_handoff import resolve_envelope,NestedNativeGuard,NativeDAGInput,DAGSource
        from .source_association import ExternalAssociationAdapter,AssociationRow,AssociationBatch
        from .live_cut_guard import FIXTURE
        from .goa_native import NativeBinding,native_page_geometry
        from .stock_resource import ResourceRequest,StockChemistryReader,ResourceLease
        from .extraction import ExtractionBudget,GraphRequest,extract_view
        from .proofs import Query,reason
        from .goa_native_bridge import ReasonViewOwner
        from .stock_role_transport import match_stock_role_plan,audit_stock_window
        random.seed(20261206);np.random.seed(20261206);torch.manual_seed(20261206);torch.set_num_threads(1)
        core=tiny_core();bank=NativeKnowledgeCore(2,Layout(),capacity=1)
        vec=(core.get_vec64(1)+core.get_vec64(3)).detach().cpu().numpy()
        cue=tuple(float(v) for v in vec)
        source=HarmonicCode.from_fields(bank.layout,tuple(vec[s] for s in bank.layout.slices[:3]))
        # Original stock test fixture lesson. No event/tick is fabricated or
        # forced. Only completed eventful lesson can commit Native Page.
        start=int(core.chemistry.tick)
        with core.native_knowledge_session(bank,source,mode='observe',budget=2) as session:
            stats=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('diagnostic-fixture',[1,3],[1,2,3,4,5,6,7],2.5)],wave_idx=1)
        updates=int(stats.get('spiking_token_updates',0));train_ticks=int(core.chemistry.tick)-start
        self.assertGreater(updates,0);self.assertLessEqual(train_ticks,128)
        self.assertEqual(core.chemistry.tick,core.moe_cortex.global_clock_tick)
        self.assertEqual(session.learn_observed('fixture-page'),'acquired')
        page,=bank.pages
        actual_events=[e for a,e in session.events if e.key==page.event]
        self.assertEqual(len(actual_events),1);acq,=actual_events
        self.assertGreater(acq.spikes,0);self.assertGreater(acq.mesh_tags,0);self.assertTrue(acq.local_delivery)
        self.assertEqual(acq.source,page.code.fingerprint)
        view=CoordinateView(core,bank);lease=view.compose(*(view.address(page.key,r) for r in ROLES))
        core.configure_online_learning(enabled=False);bank_pin=bank.fingerprint()
        projector=core.spiking_language_loop.w_projector.detach().clone()
        # Actual stock current plan from paused stock Window (no tick/finish).
        with role_session(core,bank,view=view,lease=lease,mode='observe',budget=2,record_dendrites=False):
            with port.knowledge_window(core,core.get_vec64(1),0) as pending:
                current_plan=pending.plan
        self.assertEqual(core.chemistry.tick,start+train_ticks)
        self.assertEqual(bank.fingerprint(),bank_pin)
        # Synthetic graph association only: this actual HKB Map has an explicit
        # fixture fact, but the stock Page acquisition did not certify it.
        world=hkb.Map({'a':'A','b':'B'},(hkb.Role('p','A','B'),),(hkb.Fact('fixture-fact','ctx','a','p','b','fixture-group'),))
        q=Query('a','p');nb=NestedBudget();eb=ExtractionBudget(max_work_units=50000,max_lookups=100,max_role_checks=100,max_rows=100,max_nodes=100,max_edges=100,max_roles=32)
        nr=nested_reason(world,q,(),owner='fixture-owner',context='ctx',expected_generation=world.version,expected_scope_version=world.scope_versions['ctx'],budget=nb)
        def complete(w,r,l):return w is world and l==() and tuple(f.obj for f in w.lookup('ctx','a','p'))==tuple(v.object for v in r.values)==('b',)
        kw=dict(cue64=cue,replay_budget=nb,verification_budget=eb,qualify_complete=complete)
        env=resolve_envelope(world,nr,(),**kw);leaf,=env.leaves
        bind=NativeBinding(leaf.fact,page.key,page.revision,page.fingerprint,page.event,page.zone,tuple((r,0) for r in ROLES),current_plan.weights[current_plan.zones.index(page.zone)])
        item=NativeDAGInput(leaf.node,leaf.ordinal,bind,lease,current_plan)
        addresses=tuple((a.key,a.role,a.revision,a.page_sha,a.event,a.field_sha) for a in lease.addresses)
        # These labels are explicitly fixture receipt handles; no invented
        # physical Event used. External auth must inspect actual object from
        # stock session, not a reconstruction from Page.event.
        source_ref=DAGSource(leaf.fact.id,leaf.independence_group,sha256(b'fixture association handle').hexdigest(),lease.h.fingerprint,addresses,current_plan.zones,current_plan.weights,current_plan.energy,lease.lineage,lease.context_epoch)
        row=AssociationRow(leaf.node,leaf.ordinal,leaf.fact,source_ref,acq,sha256(b'fixture actual session event handle').hexdigest())
        authority=object();clock=object();tick=int(core.chemistry.tick)
        batch=AssociationBatch(FIXTURE,authority,clock,world,core,bank,1,tick,tick,bank.revision,env.snapshot,env.seal,env.law_digest,(row,))
        def auth(b,r,p):return b is batch and r is row and r.acquisition_event is acq and p is page and any(e is acq for a,e in session.events)
        assoc=ExternalAssociationAdapter(read_batch=lambda:batch,authenticate_acquisition=auth,authority=authority,clock=clock,owner=core,bank=bank,allow_fixture=True)
        a=assoc.admit(world,env,(item,));self.assertFalse(a.execution_permitted)
        guard=NestedNativeGuard(capture_current=assoc.bind_capture(world,env,(item,)),authority=authority,clock=clock,owner=core,bank=bank,view=view,allow_fixture=True)
        admitted=guard.consume(guard.issue(world,nr,(),(item,),**kw))
        self.assertEqual(len(admitted.steps[0].routes),3);self.assertFalse(admitted.execution_permitted)
        # Actual stock paused ATP/ADO, not reconstructed from energy-only rows.
        rq=ResourceRequest(env.snapshot,source.fingerprint,env.seal,(0,1));ob=StockChemistryReader(core).read(rq)
        self.assertEqual(ob.tick,tick);self.assertEqual(ob.energy,tuple(float(core.chemistry.zone_atp[z])*(1-float(core.chemistry.zone_ado[z])) for z in (0,1)))
        rl=ResourceLease(core,current_snapshot=lambda:env.snapshot,qualify_owner=lambda req,owner:req is rq and owner is core)
        rt=rl.issue(rq);quota=rl.consume(rt,100);self.assertGreater(quota.effective_budget,0);rl.verify_after(rt,quota.receipt_sha)
        self.assertEqual(core.chemistry.tick,tick);self.assertEqual(bank.fingerprint(),bank_pin)
        # Real READ diagnostics in existing stock observe and CB role sessions.
        # Sequential reads have different state/clock: not causal A/B or a
        # content-quality comparison. GOA did not launch these sessions.
        graph=extract_view(world,GraphRequest('fixture-owner',world.version,'ctx',('p',),1,subjects=('a',),expected_scope_version=world.scope_versions['ctx']),eb,owner='fixture-owner')
        pr=reason(graph,Query('a','p','b'),(),current_owner='fixture-owner',current_generation=world.version,current_scope_version=world.scope_versions['ctx'],budget=1024,current_law_versions=world.scope_versions)
        read_metrics={}
        for mode in ('observe','CB'):
            clock0=int(core.chemistry.tick)
            with role_session(core,bank,view=view,lease=lease,budget=2,mode=mode,record_dendrites=False) as receipt:
                core.pure_neural_generate_response('neurons sensory',max_tokens=3,enable_active_inference=False)
                local=port._SESSION.get();events=tuple(local.events)
            used=int(core.chemistry.tick)-clock0
            self.assertGreater(used,0);self.assertLessEqual(used,128)
            self.assertEqual(core.chemistry.tick,core.moe_cortex.global_clock_tick)
            self.assertTrue(receipt);audits=[]
            for w in receipt:
                self.assertEqual([r['role'] for r in w['resonances']],list(ROLES));self.assertEqual(w['deferred'],[])
                self.assertEqual(w['activation_source'],source.fingerprint);self.assertEqual(w['operator_calls'],0)
                local_events=tuple((a,e) for a,e in events if w['start']<e.tick<=w['start']+w['ticks'])
                self.assertTrue(local_events);plan=local_events[0][0]
                self.assertTrue(all(a is plan for a,e in local_events))
                fbind=NativeBinding(leaf.fact,page.key,page.revision,page.fingerprint,page.event,page.zone,tuple((r,0) for r in ROLES),plan.weights[plan.zones.index(page.zone)])
                o=ReasonViewOwner(owner='fixture-owner',get_map=lambda:world,view=graph,result=pr,cue64=cue,operator='stock-runtime-fixture',uncertainty=.0,rules=(),extraction_budget=eb,reason_budget=1024,resolve_lanes=lambda f:native_page_geometry(fbind,page) if f==leaf.fact else ())
                r=o.readout();t=r.issue(o.request)
                match=match_stock_role_plan(r,t,owner=core,bank=bank,view=view,lease=lease,activation=plan,qualify_owner=lambda snap,owner,b:snap==env.snapshot and owner is core and b is bank)
                audit=audit_stock_window(match,w,owner=core,bank=bank,view=view,lease=lease,current_snapshot=lambda:env.snapshot,qualify_owner=lambda snap,owner,b:snap==env.snapshot and owner is core and b is bank,max_gain=.1,events=tuple(e for a,e in local_events))
                audits.append(audit)
            self.assertEqual(bank.fingerprint(),bank_pin);self.assertTrue(torch.equal(projector,core.spiking_language_loop.w_projector))
            read_metrics[mode]=dict(ticks=used,windows=len(receipt),rows=sum(a.checked_deliveries for a in audits),positive=sum(a.positive_deliveries for a in audits),event_rows=sum(a.matched_event_rows for a in audits),events=len(events),eventful_observations=sum(e.local_delivery and e.spikes>0 and e.mesh_tags>0 for a,e in events),matched_role_occurrences=sum(a.matched_event_roles for a in audits))
        self.assertEqual(read_metrics['observe']['positive'],0)
        self.assertGreater(read_metrics['CB']['positive'],0)
        print('GOA_STOCK_NATIVE_FIXTURE',dict(training_ticks=train_ticks,updates=updates,acq_spikes=acq.spikes,acq_tags=acq.mesh_tags,acq_tick=acq.tick,chemistry_tick=tick,atp=ob.atp,ado=ob.ado,resource_cap=quota.effective_budget,reads=read_metrics,graph_source_authority=False,execution_permitted=False))
