"""Actual stock two-source acquisition + detached recursive external join.

Observed stock Events real objects from two native sessions, HKB labels,
laws, cut and external receipt handles synthetic fixture only. No firing.
"""
import importlib.util,os,sys,unittest,random
from hashlib import sha256
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch

@unittest.skipUnless(os.environ.get('GOA_RUN_STOCK_NATIVE')=='1','opt-in stock CPU runtime test; set GOA_RUN_STOCK_NATIVE=1')
class RecursiveStockAssociationOptional(unittest.TestCase):
    def test_selected_recursive_envelope_actual_two_leaf_stock_association(self):
        if importlib.util.find_spec('torch') is None:self.skipTest('PyTorch CPU runtime unavailable')
        import torch,numpy as np
        fixture_path=os.environ.get('GOA_STOCK_TEST_DIR')
        if fixture_path is None:
            fixture_path=next((str(p/'tests') for p in Path(__file__).resolve().parents if (p/'tests/test_v19_spiking_language.py').is_file()),None)
        if fixture_path is None or not (Path(fixture_path)/'test_v19_spiking_language.py').is_file():self.skipTest('stock tiny_core fixture not available in sparse checkout')
        if fixture_path not in sys.path:sys.path.insert(0,fixture_path)
        hkb_file=os.environ.get('HKB_CORE_FILE') or os.environ.get('GOA_HKB_CORE_PATH') or os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not hkb_file:self.skipTest('exact HKB U16 core required')
        from .benchmark_proofs_hkb import load_core,OWNER
        from .benchmark_recursive_reasoning import fixture,FULL,S
        hkb=load_core(hkb_file)
        from test_v19_spiking_language import tiny_core
        from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair
        from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,ROLES
        from ziwago.memory.native_knowledge_coordinates import CoordinateView
        from ziwago.memory.native_role_resonance import role_session
        from ziwago.memory import native_knowledge_port as port
        from ziwago.organism.trainer_handoff import data_sha256
        from ziwago.organism.native_slot_bundle import export_native_bundle
        from .hkb_direct import bind_hkb_read
        from .law_catalog import caller_catalog_pin,CatalogBudget
        from .recursive_reasoning import recursive_reason
        from .linear_recursive import linear_recursive
        from .regular_recursive import regular_recursive
        from .left_regular import left_regular
        from .recursive_handoff import recursive_envelope
        from .recursive_source_association import RecursiveSourceGuard,RecursiveAssociationBatch,RecursiveAssociationRow,RecursiveNativeInput
        from .observed_source_contract import ObservedSourceClaim
        from .nested_handoff import DAGSource
        from .live_cut_guard import FIXTURE,LIVE
        from .selected_acquisition_lane import SelectedAcquisition,SelectedLane
        from .goa_native import NativeBinding
        random.seed(20261206);np.random.seed(20261206);torch.manual_seed(20261206);torch.set_num_threads(1)
        core=tiny_core();bank=NativeKnowledgeCore(2,Layout(),capacity=2);view=CoordinateView(core,bank)
        captured=[];metrics=[];stale=None;cue=None
        for i,(prompt,answer) in enumerate((([1,3],[1,2,3,4,5,6,7]),([4,5],[6,7,2,3,4,1,5]))):
            v=sum((core.get_vec64(j) for j in prompt)).detach().cpu().numpy()
            if i==0:cue=tuple(float(x) for x in v)
            h=HarmonicCode.from_fields(bank.layout,tuple(v[s] for s in bank.layout.slices[:3]))
            start=int(core.chemistry.tick)
            with core.native_knowledge_session(bank,h,mode='observe',budget=2) as session:
                stats=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('diagnostic-fixture',prompt,answer,2.5)],wave_idx=i+1)
            updates=int(stats.get('spiking_token_updates',0));ticks=int(core.chemistry.tick)-start
            status=session.learn_observed(f'fixture-page-{i}') if updates else 'no_native_update'
            m=dict(lesson=i,status=status,ticks=ticks,updates=updates,events=len(session.events),eventful=sum(e.local_delivery and e.spikes>0 and e.mesh_tags>0 for a,e in session.events))
            page=next((p for p in bank.pages if p.key==f'fixture-page-{i}'),None)
            if page is not None:
                event,=tuple(e for a,e in session.events if e.key==page.event)
                self.assertEqual(event.source,page.code.fingerprint);self.assertEqual(event.source,h.fingerprint)
                self.assertTrue(event.local_delivery and event.spikes>0 and event.mesh_tags>0)
                captured.append((page,event,session,h));m.update(acq_tick=event.tick,zone=event.zone,spikes=event.spikes,mesh_tags=event.mesh_tags)
                if i==0:stale=view.compose(*(view.address(page.key,r) for r in ROLES))
            metrics.append(m);self.assertLessEqual(ticks,128)
        print('GOA_RECURSIVE_STOCK_ASSOC_ACQUISITION',metrics)
        self.assertEqual(len(captured),2,'two actual stock acquired pages required; no retries')
        self.assertNotEqual(captured[0][1].key,captured[1][1].key);self.assertNotEqual(captured[0][1].source,captured[1][1].source)
        core.configure_online_learning(enabled=False);snap=lambda:data_sha256(core.export_runtime_state());weights=lambda:data_sha256(export_native_bundle(core)['weights'])
        parent=snap();bank_pin=bank.fingerprint();weight_pin=weights();clock=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
        def unchanged():
            self.assertEqual(snap(),parent);self.assertEqual(bank.fingerprint(),bank_pin);self.assertEqual(weights(),weight_pin)
            self.assertEqual((core.chemistry.tick,core.moe_cortex.global_clock_tick),clock)
        def deny(*a,**kw):raise AssertionError('recursive association attempted physical tick')
        authority=object();incarnation=object();binding=bind_hkb_read(hkb.read);cb=CatalogBudget();opts=dict(selected_object='x2',cue64=cue,verification_budget=FULL,catalog_budget=cb)
        saved=None;success=[]
        with patch.object(type(core.life),'tick',deny):
            repeated_world,repeated_q,_=fixture(hkb,3,[(0,0),(0,1)],direction='right')
            repeated_laws=(hkb.Law('fold',('step',),'reach'),hkb.Law('advance',('edge','reach'),'step'),hkb.Law('seed',('edge','edge','edge'),'reach'))
            cases=((fixture(hkb,3,[(0,1),(1,2)],direction='left'),(recursive_reason,linear_recursive,left_regular),'x2',('x1','x2')),
                   (fixture(hkb,3,[(0,1),(1,2)],direction='right'),(recursive_reason,linear_recursive,regular_recursive),'x2',('x1','x2')),
                   ((repeated_world,repeated_q,repeated_laws),(regular_recursive,),'x1',('x0','x1')))
            repeated_case=None
            for case,ops,selected,alternatives in cases:
                world,q,laws=case;pin,_=caller_catalog_pin(binding,world,laws,owner=OWNER,context=S)
                args=(binding,world,pin,q,laws);local_opts=dict(opts,selected_object=selected)
                for op in ops:
                    result=op(*args,budget=FULL);env=recursive_envelope(*args,result,**local_opts)
                    self.assertFalse(env.unique_value);self.assertEqual(tuple(x.object for x in env.alternatives),alternatives)
                    self.assertEqual([x.fact.id for x in env.receipts],['f0','f1'])
                    rows=[];items=[]
                    for leaf,(page,event,session,h) in zip(env.receipts,captured):
                        lease=view.compose(*(view.address(page.key,r) for r in ROLES))
                        with role_session(core,bank,view=view,lease=lease,mode='CB',budget=2,record_dendrites=False):
                            with port.knowledge_window(core,core.get_vec64(1),0) as pending:plan=pending.plan
                        nb=NativeBinding(leaf.fact,page.key,page.revision,page.fingerprint,page.event,page.zone,tuple((r,0) for r in ROLES),plan.weights[plan.zones.index(page.zone)])
                        occurs=tuple((n,i,env.nodes[n].rank) for n,i in leaf.occurrences)
                        items.append(RecursiveNativeInput(occurs,nb,lease,plan))
                        ref=DAGSource(leaf.fact.id,leaf.independence_group,sha256(('fixture-association:'+leaf.fact.id).encode()).hexdigest(),lease.h.fingerprint,
                            tuple((a.key,a.role,a.revision,a.page_sha,a.event,a.field_sha) for a in lease.addresses),plan.zones,plan.weights,plan.energy,lease.lineage,lease.context_epoch)
                        rows.append(RecursiveAssociationRow(occurs,ObservedSourceClaim(leaf.fact,ref,event,sha256(('fixture-observed:'+leaf.fact.id).encode()).hexdigest())))
                    rows=tuple(rows);items=tuple(items);batch=RecursiveAssociationBatch(FIXTURE,authority,incarnation,world,core,bank,1,*clock,bank.revision,env.snapshot,env.catalog_pin,env.proof_certificate,env.seal,env.selected,env.alternatives,rows)
                    def auth(b,row,page):
                        for ref,(p,e,s,h) in zip(rows,captured):
                            if (row.source.fact==ref.source.fact and row.source.native.receipt_sha==ref.source.native.receipt_sha and row.source.observed_event_receipt==ref.source.observed_event_receipt and page is p and row.source.event is e and any(x is e for a,x in s.events)):
                                return True
                        return False
                    guard=RecursiveSourceGuard(read_batch=lambda:batch,authenticate_acquisition=auth,authority=authority,clock=incarnation,owner=core,bank=bank,view=view,allow_fixture=True)
                    a=guard.consume(guard.issue(*args,result,env,items,**local_opts))
                    self.assertEqual(len(a.steps),2);self.assertEqual(sum(len(s.routes) for s in a.steps),6)
                    self.assertFalse(a.execution_permitted or a.production_association_permitted or a.conditional_law_authority_qualified or a.independent_evidence_qualified)
                    for step,(page,event,session,h) in zip(a.steps,captured):
                        self.assertEqual(tuple(r.kind for r in step.routes),ROLES)
                        self.assertTrue(all((r.page_key,r.page_event,r.page_sha)==(page.key,event.key,page.fingerprint) for r in step.routes))
                        self.assertEqual(step.source.activation_source,event.source)
                    success.append((env.method,len(env.nodes),env.selected_rank,len(a.steps),sum(len(s.routes) for s in a.steps),sum(len(s.occurrences) for s in a.steps)))
                    if selected=='x1':
                        self.assertEqual(len(a.steps[0].occurrences),2)
                        self.assertEqual(len(a.steps),2)
                        # Repeated f0 is an ordered logical occurrence, not
                        # a second Page/Event or an extra physical lane.
                        repeated_case=env
                        badrows=(replace(rows[0],occurrences=rows[0].occurrences[:1]),rows[1])
                        bad=replace(batch,rows=badrows)
                        g=RecursiveSourceGuard(read_batch=lambda:bad,authenticate_acquisition=auth,authority=authority,clock=incarnation,owner=core,bank=bank,view=view,allow_fixture=True)
                        with self.assertRaisesRegex(ValueError,'occurrence or rank'):g.issue(*args,result,env,items,**local_opts)
                    unchanged()
                    if saved is None:saved=(args,result,env,items,batch,rows,auth)
            self.assertIsNotNone(repeated_case)
            args,result,env,items,batch,rows,auth=saved
            # Re-bind independent fixture ledger auth to the saved rows;
            # Python loop closures must not refer to last operator's rows.
            def auth_saved(b,row,page):
                for ref,(p,e,s,h) in zip(rows,captured):
                    if (row.source.fact==ref.source.fact and row.source.native.receipt_sha==ref.source.native.receipt_sha and row.source.observed_event_receipt==ref.source.observed_event_receipt and page is p and row.source.event is e and any(x is e for a,x in s.events)):
                        return True
                return False
            r0,r1=rows;i0,i1=items
            def guard(offered=batch,auth=auth_saved,allow=True):
                return RecursiveSourceGuard(read_batch=lambda:offered,authenticate_acquisition=auth,authority=authority,clock=incarnation,owner=core,bank=bank,view=view,allow_fixture=allow)
            def attempt(offered=batch,ins=items,e=env,res=result,override=None,auth=auth_saved,allow=True):
                g=guard(offered,auth,allow);kw=opts if override is None else dict(opts,**override)
                return g.consume(g.issue(*args,res,e,ins,**kw))
            # Independent current full proof/alternative revalidation catches
            # altered envelope even when external metadata repeats that error.
            forged=replace(env,alternatives=env.alternatives[:1]);omitted=replace(env,receipts=env.receipts[:1]);bad_rank=replace(r0,occurrences=((r0.occurrences[0][0],r0.occurrences[0][1],1),))
            equal_world,_,_=fixture(hkb,3,[(0,1),(1,2)],direction='left')
            self.assertEqual(equal_world.version,args[1].version);self.assertIsNot(equal_world,args[1])
            controls=(
                ('selection',lambda:attempt(override={'selected_object':'x1'})),
                ('alternatives',lambda:attempt(replace(batch,alternatives=forged.alternatives),e=forged)),
                ('leaf-dedup',lambda:attempt(replace(batch,rows=rows[:1]),ins=items[:1],e=omitted)),
                ('missing-row',lambda:attempt(replace(batch,rows=rows[:1]))),
                ('row-order',lambda:attempt(replace(batch,rows=rows[::-1]))),
                ('input-order',lambda:attempt(ins=items[::-1])),
                ('occurrence-rank',lambda:attempt(replace(batch,rows=(bad_rank,r1)))),
                ('source-swapped',lambda:attempt(replace(batch,rows=(replace(r0,source=r1.source),r1)))),
                ('event-swap',lambda:attempt(replace(batch,rows=(replace(r0,source=replace(r0.source,event=r1.source.event)),r1)))),
                ('cross-event-replay',lambda:attempt(replace(batch,rows=(r0,replace(r1,source=replace(r1.source,event=r0.source.event)))))),
                ('duplicate-observer-receipt',lambda:attempt(replace(batch,rows=(r0,replace(r1,source=replace(r1.source,observed_event_receipt=r0.source.observed_event_receipt)))))),
                ('duplicate-source-receipt',lambda:attempt(replace(batch,rows=(r0,replace(r1,source=replace(r1.source,native=replace(r1.source.native,receipt_sha=r0.source.native.receipt_sha))))))),
                ('duplicate-page',lambda:attempt(ins=(i0,replace(i1,binding=replace(i1.binding,page_key=i0.binding.page_key))))),
                ('lease-swap',lambda:attempt(ins=(replace(i0,lease=i1.lease),i1))),
                ('stale-real-lease',lambda:attempt(ins=(replace(i0,lease=stale),i1))),
                ('wrong-revision',lambda:attempt(replace(batch,bank_revision=stale.bank_revision))),
                ('catalog',lambda:attempt(replace(batch,catalog_pin=replace(batch.catalog_pin,catalog_digest='a'*64)))),
                ('same-content-other-map',lambda:attempt(replace(batch,world=equal_world))),
                ('foreign-clock',lambda:attempt(replace(batch,clock=object()))),
                ('proof',lambda:attempt(replace(batch,proof_certificate='b'*64))),
                ('foreign-group',lambda:attempt(replace(batch,rows=(replace(r0,source=replace(r0.source,native=replace(r0.source.native,group='other'))),r1)))),
                ('owner-auth',lambda:attempt(auth=lambda *a:False)),
                ('fixture-live',lambda:attempt(allow=False)),
            )
            for name,run in controls:
                with self.subTest(control=name):
                    if name in ('cross-event-replay','duplicate-observer-receipt','duplicate-source-receipt','duplicate-page'):
                        with self.assertRaisesRegex(ValueError,'physical source/Event receipt replay'):run()
                    elif name=='occurrence-rank':
                        with self.assertRaisesRegex(ValueError,'occurrence or rank'):run()
                    else:
                        with self.assertRaises(ValueError):run()
                    unchanged()
            # Actual runtime/HKB fixture still cannot be promoted just by
            # setting LIVE on a generic Event/source callback. No fake live
            # authority, only early rejection of a deliberately invalid origin.
            p,e,_,_=captured[0]
            lane=SelectedLane(e.tick,e.zone,'source','object',0,'a'*64,'b'*64,'b'*64,0.,None)
            receipt=SelectedAcquisition(FIXTURE,authority,incarnation,core,bank,0,0,'c'*64,True,e.source,e,lane,('d'*64,)*3,(e.spikes,e.mesh_tags),e.energy,p.key,p.revision,p.fingerprint,p.event,r0.source.observed_event_receipt)
            for claimed,auth,msg in ((None,None,'independent selected acquisition lane authority'),
                (None,lambda *a:True,'receipt for every leaf'),
                (object(),lambda *a:True,'origin/authority mismatch'),
                (receipt,lambda *a:True,'origin/authority mismatch')):
                invalid=replace(batch,origin=LIVE,rows=(replace(r0,selected_acquisition=claimed),r1))
                g=RecursiveSourceGuard(read_batch=lambda:invalid,authenticate_acquisition=lambda *a: (_ for _ in ()).throw(AssertionError('generic Event auth bypass')),authority=authority,clock=incarnation,owner=core,bank=bank,view=view,allow_fixture=True,authenticate_selected=auth)
                with self.assertRaisesRegex(ValueError,msg):g.issue(*args,result,env,items,**opts)
                unchanged()
            old=replace(receipt,lane=replace(lane,record='old-page',old_page=('old-page',0,'e'*64,'old-event','f'*64)))
            invalid=replace(batch,rows=(replace(r0,selected_acquisition=old),r1))
            g=RecursiveSourceGuard(read_batch=lambda:invalid,authenticate_acquisition=lambda *a: (_ for _ in ()).throw(AssertionError('generic Event auth bypass')),authority=authority,clock=incarnation,owner=core,bank=bank,view=view,allow_fixture=True,authenticate_selected=lambda *a:True)
            with self.assertRaisesRegex(ValueError,'existing Page'):g.issue(*args,result,env,items,**opts)
            unchanged()
            # Separate exact cut transition and one-use tests. Provider's
            # fixture ledger still authenticates actual rows, but new epoch
            # cannot consume prior admitted ticket.
            current=[batch]
            g=RecursiveSourceGuard(read_batch=lambda:current[0],authenticate_acquisition=auth_saved,authority=authority,clock=incarnation,owner=core,bank=bank,view=view,allow_fixture=True)
            t=g.issue(*args,result,env,items,**opts);current[0]=replace(batch,epoch=batch.epoch+2)
            with self.assertRaisesRegex(ValueError,'changed or ABA'):g.consume(t)
            with self.assertRaises(ValueError):g.consume(t)
            unchanged();g=guard();t=g.issue(*args,result,env,items,**opts)
            with self.assertRaises(ValueError):g.consume(replace(t))
            with self.assertRaises(ValueError):g.consume(t)
            unchanged();g=guard();t=g.issue(*args,result,env,items,**opts);g.consume(t)
            with self.assertRaises(ValueError):g.consume(t)
            unchanged()
        print('GOA_RECURSIVE_STOCK_ASSOC_END',dict(success=success,controls=len(controls)+11,actual_ticks=clock[0],preflight_ticks=0,state_unchanged=True,fixture_only=True,execution_permitted=False))
