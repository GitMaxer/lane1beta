"""Opt-in stock CPU A/B: same exact paused parent, detached GOA preflight only.

Fresh synthetic tiny stock owner, real acquired Event/Page, no model files.
Two native CB read sessions run independently restored exact state; only B
executes detached HKB envelope/source/chemistry preflight. This is a negative
non-interference qualification, not evidence of semantic or neural utility.
"""
import importlib.util,os,sys,unittest,random
from hashlib import sha256
from pathlib import Path
from dataclasses import asdict,replace
from unittest.mock import patch

@unittest.skipUnless(os.environ.get('GOA_RUN_STOCK_NATIVE')=='1','opt-in stock CPU runtime test; set GOA_RUN_STOCK_NATIVE=1')
class StockNoninterferenceOptional(unittest.TestCase):
    def test_exact_parent_noninterference_and_tampered_zero_ticks(self):
        if importlib.util.find_spec('torch') is None:self.skipTest('PyTorch CPU runtime unavailable')
        import torch,numpy as np
        fixture_path=os.environ.get('GOA_STOCK_TEST_DIR')
        if fixture_path is None:
            fixture_path=next((str(p/'tests') for p in Path(__file__).resolve().parents if (p/'tests/test_v19_spiking_language.py').is_file()),None)
        if fixture_path is None or not (Path(fixture_path)/'test_v19_spiking_language.py').is_file():self.skipTest('stock tiny_core fixture not available in sparse checkout')
        if fixture_path not in sys.path:sys.path.insert(0,fixture_path)
        hkb_file=os.environ.get('HKB_CORE_FILE') or os.environ.get('GOA_HKB_CORE_PATH') or os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not hkb_file:self.skipTest('exact HKB U16 core required for fixture association')
        spec=importlib.util.spec_from_file_location('goa_stock_ab_hkb',hkb_file);hkb=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hkb;spec.loader.exec_module(hkb)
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
        from .stock_resource import ResourceRequest,ResourceLease
        from .extraction import ExtractionBudget
        from .proofs import Query
        random.seed(20261206);np.random.seed(20261206);torch.manual_seed(20261206);torch.set_num_threads(1)
        core=tiny_core();bank=NativeKnowledgeCore(2,Layout(),capacity=1)
        vec=(core.get_vec64(1)+core.get_vec64(3)).detach().cpu().numpy();cue=tuple(float(v) for v in vec)
        source=HarmonicCode.from_fields(bank.layout,tuple(vec[s] for s in bank.layout.slices[:3]))
        start=int(core.chemistry.tick)
        with core.native_knowledge_session(bank,source,mode='observe',budget=2) as session:
            stats=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('diagnostic-fixture',[1,3],[1,2,3,4,5,6,7],2.5)],wave_idx=1)
        trained=int(core.chemistry.tick)-start;self.assertLessEqual(trained,128);self.assertGreater(stats.get('spiking_token_updates',0),0)
        self.assertEqual(session.learn_observed('fixture-page'),'acquired')
        page,=bank.pages;acq,=tuple(e for a,e in session.events if e.key==page.event)
        self.assertGreater(acq.spikes,0);self.assertGreater(acq.mesh_tags,0);self.assertTrue(acq.local_delivery)
        view=CoordinateView(core,bank);lease=view.compose(*(view.address(page.key,r) for r in ROLES))
        core.configure_online_learning(enabled=False)
        # Complete native snapshot includes both RNG states and full cortical/
        # language runtime. Clone data for true restore; never hash a mutable
        # tensor alias as if it were the initial parent.
        original=core.export_runtime_state();parent_sha=data_sha256(original)
        weights=lambda:data_sha256(export_native_bundle(core)['weights'])
        snapshot=lambda:data_sha256(core.export_runtime_state())
        bank_sha=bank.fingerprint();weight_sha=weights();pclock=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
        self.assertEqual(snapshot(),parent_sha);self.assertEqual(pclock,(trained,trained))
        def parent_check():
            self.assertEqual(snapshot(),parent_sha);self.assertEqual(bank.fingerprint(),bank_sha);self.assertEqual(weights(),weight_sha)
            self.assertEqual((core.chemistry.tick,core.moe_cortex.global_clock_tick),pclock)
            self.assertEqual(view.validate(lease,owner=core,bank=bank).fingerprint,source.fingerprint)
        def restore():
            core.load_runtime_state(original,remove_missing_attributes=True)
            parent_check()
        parent_check()

        # Compare actual every-tick read outcomes, including the two query
        # preparation ticks outside the 12 role-window rows. Symmetric local
        # observer wraps the stock tick only; does not change args/results,
        # control flow, RNG, chemistry or dtype. Raw tensors never persisted.
        def physical_read():
            tick_rows=[];orig=type(core.life).tick
            def observed_tick(life,owner,*args,**kwargs):
                pre=(int(owner.chemistry.tick),int(owner.moe_cortex.global_clock_tick))
                out=orig(life,owner,*args,**kwargs)
                post=(int(owner.chemistry.tick),int(owner.moe_cortex.global_clock_tick))
                self.assertEqual(post,(pre[0]+1,pre[1]+1))
                frames=[]
                for f in out.zone_event_frames:
                    c=f.chemistry
                    self.assertIsNotNone(c);self.assertEqual(c.tick_id,f.tick_id)
                    frames.append((f.tick_id, data_sha256((f.active_zone_ids,f.zone_weights,f.spikes_by_zone,
                        f.mesh_activity,f.mesh_winner_zones,f.mesh_final_source,f.prediction_error_by_zone,
                        f.zone_afferents,f.router_input)),data_sha256((c.tick_id,c.phase,c.zone_state,c.global_state,c.reference_state,c.mesh_phasic_da_enabled))))
                chem=owner.chemistry
                tick_rows.append((pre,post,tuple(frames),data_sha256((chem.zone_atp,chem.zone_ado,chem.zone_load,chem.phase,chem.time_ms))))
                return out
            with patch.object(type(core.life),'tick',observed_tick):
                with role_session(core,bank,view=view,lease=lease,mode='CB',budget=2,record_dendrites=False) as receipt:
                    out=core.pure_neural_generate_response('neurons sensory',max_tokens=3,enable_active_inference=False)
                    events=tuple(port._SESSION.get().events)
            self.assertGreater(len(tick_rows),0);self.assertLessEqual(len(tick_rows),128)
            # Current clock delta is compared separately from actual call
            # count, so rollback/replayed branches cannot disappear in a sum.
            used=int(core.chemistry.tick)-pclock[0]
            self.assertEqual(len(tick_rows),used)
            self.assertEqual(core.chemistry.tick,core.moe_cortex.global_clock_tick)
            self.assertEqual(bank.fingerprint(),bank_sha);self.assertEqual(weights(),weight_sha)
            # Whole output minus a single nonsemantic wall-clock field.
            out=dict(out);out.pop('latency_ms',None)
            plan_rows=[(a.source,a.zones,a.weights,a.energy,a.budget,a.revision,a.features.shape,a.features.dtype.str,a.features.tobytes()) for a,e in events]
            counts=dict(ticks=used,frames=sum(len(r[2]) for r in tick_rows),windows=len(receipt),rows=sum(len(w['deliveries']) for w in receipt),positive=sum(r['dose']>0 for w in receipt for r in w['deliveries']),events=len(events),eventful=sum(e.local_delivery and e.spikes>0 and e.mesh_tags>0 for a,e in events))
            return dict(ticks=data_sha256(tick_rows),windows=data_sha256(receipt),events=data_sha256([asdict(e) for a,e in events]),activation=data_sha256(plan_rows),output=data_sha256(out),final=snapshot(),weights=weights(),bank=bank.fingerprint(),clocks=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)),counts=counts)

        # A: stock baseline, no GOA envelope or source-association preflight.
        a=physical_read();restore()

        # B and rejection controls: independent explicit fixture association
        # with actual stock page/event; no production source claim.
        world=hkb.Map({'a':'A','b':'B'},(hkb.Role('p','A','B'),),(hkb.Fact('fixture-fact','ctx','a','p','b','fixture-group'),))
        nb=NestedBudget();eb=ExtractionBudget(max_work_units=50000,max_lookups=100,max_role_checks=100,max_rows=100,max_nodes=100,max_edges=100,max_roles=32)
        nr=nested_reason(world,Query('a','p'),(),owner='fixture-owner',context='ctx',expected_generation=world.version,expected_scope_version=world.scope_versions['ctx'],budget=nb)
        def complete(w,r,l):return w is world and l==() and tuple(f.obj for f in w.lookup('ctx','a','p'))==tuple(v.object for v in r.values)==('b',)
        kw=dict(cue64=cue,replay_budget=nb,verification_budget=eb,qualify_complete=complete)
        def prepare(epoch,tamper=None):
            env=resolve_envelope(world,nr,(),**kw);leaf,=env.leaves
            with role_session(core,bank,view=view,lease=lease,mode='CB',budget=2,record_dendrites=False):
                with port.knowledge_window(core,core.get_vec64(1),0) as pending:plan=pending.plan
            bind=NativeBinding(leaf.fact,page.key,page.revision,page.fingerprint,page.event,page.zone,tuple((r,0) for r in ROLES),plan.weights[plan.zones.index(page.zone)])
            item=NativeDAGInput(leaf.node,leaf.ordinal,bind,lease,plan)
            addresses=tuple((a.key,a.role,a.revision,a.page_sha,a.event,a.field_sha) for a in lease.addresses)
            ref=DAGSource(leaf.fact.id,leaf.independence_group,sha256(b'fixture association handle').hexdigest(),lease.h.fingerprint,addresses,plan.zones,plan.weights,plan.energy,lease.lineage,lease.context_epoch)
            row=AssociationRow(leaf.node,leaf.ordinal,leaf.fact,ref,acq,sha256(b'fixture actual stock event handle').hexdigest())
            authority=object();clock=object();tick=int(core.chemistry.tick)
            batch=AssociationBatch(FIXTURE,authority,clock,world,core,bank,epoch,tick,tick,bank.revision,env.snapshot,env.seal,env.law_digest,(row,))
            def auth(b,r,p):return b is batch and r is row and r.acquisition_event is acq and p is page and any(e is acq for a,e in session.events)
            if tamper=='source':offered=replace(batch,rows=(replace(row,native=replace(ref,activation_source='f'*64)),))
            elif tamper=='observer':offered=replace(batch,rows=(replace(row,observed_event_receipt='a'*64),))
            elif tamper=='scope':offered=replace(batch,snapshot=replace(batch.snapshot,scope_version='foreign'))
            else:offered=batch
            assoc=ExternalAssociationAdapter(read_batch=lambda:offered,authenticate_acquisition=auth,authority=authority,clock=clock,owner=core,bank=bank,allow_fixture=True)
            guard=NestedNativeGuard(capture_current=assoc.bind_capture(world,env,(item,)),authority=authority,clock=clock,owner=core,bank=bank,view=view,allow_fixture=True)
            admitted=guard.consume(guard.issue(world,nr,(),(item,),**kw))
            self.assertFalse(admitted.execution_permitted);self.assertEqual(len(admitted.steps[0].routes),3)
            req=ResourceRequest(env.snapshot,source.fingerprint,env.seal,(0,1))
            resource=ResourceLease(core,current_snapshot=lambda:env.snapshot,qualify_owner=lambda r,o:r is req and o is core)
            ticket=resource.issue(req);quota=resource.consume(ticket,100);resource.verify_after(ticket,quota.receipt_sha)
            return quota.effective_budget

        # No GOA preflight may invoke a physical tick, transiently or at
        # commit; class-level observer catches attempts, parent bytes catch
        # any state/RNG changes. Never inject this assertion in stock arms.
        def deny_tick(*args,**kwargs):raise AssertionError('GOA preflight attempted a physical tick')
        with patch.object(type(core.life),'tick',deny_tick):
            for i,kind in enumerate(('source','observer','scope')):
                with self.assertRaises(ValueError):prepare(10+i,kind)
                parent_check()
            cap=prepare(20)
            parent_check()
        # B receives exactly the same restored parent, actual source/lease,
        # and identical stock CB code/inputs/budget as A. No GOA firing.
        b=physical_read()
        self.assertEqual(a,b)
        restore()
        print('GOA_STOCK_NONINTERFERENCE',dict(training_ticks=trained,arm_ticks=a['counts']['ticks'],actual_total_ticks=trained+2*a['counts']['ticks'],parent_exact=True,all_comparison_pins_exact=True,preflight_zero_ticks=True,tampered_zero_ticks=3,resource_cap=cap,counts=a['counts'],full_output_except_latency=True,all_exported_native_trainable_slots_exact=True,fixture_only=True,execution_permitted=False))
