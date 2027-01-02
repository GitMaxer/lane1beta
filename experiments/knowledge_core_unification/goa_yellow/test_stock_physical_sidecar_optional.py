"""Actual stock baseline vs complete read-only physical sidecar (legacy).

Same exact restored parent, fixed stock recovery budgets 0/2/5 per query
and role source arm; sidecar added only in B. Actual live Window and stock
Event subset never edited or reconstructed. No GOA execution/HKB authority.
"""
import importlib.util,os,sys,unittest,random,math
from pathlib import Path
from dataclasses import asdict,replace
from unittest.mock import patch

@unittest.skipUnless(os.environ.get('GOA_RUN_STOCK_NATIVE')=='1','opt-in stock CPU runtime test; set GOA_RUN_STOCK_NATIVE=1')
class StockPhysicalSidecarOptional(unittest.TestCase):
    def test_legacy_actual_complete_coverage_and_noninterference(self):
        if importlib.util.find_spec('torch') is None:self.skipTest('PyTorch CPU runtime unavailable')
        import torch,numpy as np
        fixture_path=os.environ.get('GOA_STOCK_TEST_DIR')
        if fixture_path is None:
            fixture_path=next((str(p/'tests') for p in Path(__file__).resolve().parents if (p/'tests/test_v19_spiking_language.py').is_file()),None)
        if fixture_path is None or not (Path(fixture_path)/'test_v19_spiking_language.py').is_file():self.skipTest('stock tiny_core fixture not available in sparse checkout')
        if fixture_path not in sys.path:sys.path.insert(0,fixture_path)
        from test_v19_spiking_language import tiny_core
        from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair
        from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,ROLES,digest
        from ziwago.memory.native_knowledge_coordinates import CoordinateView,plan_role_read
        from ziwago.memory.native_role_resonance import role_session,RoleWindow
        from ziwago.memory import native_knowledge_port as port
        from ziwago.organism.trainer_handoff import data_sha256
        from ziwago.organism.native_slot_bundle import export_native_bundle
        from .physical_window_sidecar import PhysicalSessionCut,PhysicalWindowSidecar
        from .live_cut_guard import FIXTURE
        random.seed(20261206);np.random.seed(20261206);torch.manual_seed(20261206);torch.set_num_threads(1)
        core=tiny_core();bank=NativeKnowledgeCore(2,Layout(),capacity=2)
        lessons=(([1,3],[1,2,3,4,5,6,7]),([4,5],[6,7,2,3,4,1,5]));prompts=('neurons sensory','signals basal')
        acquired=[];train=[]
        for i,(prompt,answer) in enumerate(lessons):
            self.assertEqual(core.encode_text(prompts[i]),prompt)
            v=sum((core.get_vec64(j) for j in prompt)).detach().cpu().numpy();h=HarmonicCode.from_fields(bank.layout,tuple(v[s] for s in bank.layout.slices[:3]))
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
                acquired.append((page,event,h));m.update(acq_tick=event.tick,zone=event.zone,spikes=event.spikes,mesh_tags=event.mesh_tags)
            train.append(m);self.assertLessEqual(ticks,128)
        print('GOA_STOCK_SIDECAR_ACQUISITION',train)
        self.assertEqual(len(acquired),2,'two predeclared actual acquisitions required; no retries')
        self.assertNotEqual(acquired[0][1].source,acquired[1][1].source);self.assertNotEqual(acquired[0][1].key,acquired[1][1].key)
        core.configure_online_learning(enabled=False);view=CoordinateView(core,bank)
        leases=tuple(view.compose(*(view.address(p.key,r) for r in ROLES)) for p,e,h in acquired)
        original=core.export_runtime_state();parent=data_sha256(original);bank_pin=bank.fingerprint()
        weights=lambda:data_sha256(export_native_bundle(core)['weights'])
        weight_pin=weights();clock=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
        def parent_check():
            self.assertEqual(data_sha256(core.export_runtime_state()),parent);self.assertEqual(weights(),weight_pin);self.assertEqual(bank.fingerprint(),bank_pin)
            self.assertEqual((core.chemistry.tick,core.moe_cortex.global_clock_tick),clock)
        def restore():core.load_runtime_state(original,remove_missing_attributes=True);parent_check()
        parent_check()
        MAX_GAIN=.1;budget=2
        def run(query,source_index,mode,recovery,observe,tamper=None):
            parent_check();lease=leases[source_index];page,event,h=acquired[source_index]
            self.assertEqual(view.validate(lease,owner=core,bank=bank).fingerprint,h.fingerprint)
            tick_rows=[];frames={};score_rows=[];plans=[];ends=[];sidecar=None;audit=None;actual_observed=None;orig_tick=type(core.life).tick;orig_finish=RoleWindow.finish
            loop=core.spiking_language_loop;L=type(loop);orig_predict=L.predict
            def watch_tick(life,owner,*args,**kwargs):
                nonlocal actual_observed
                pre=(int(owner.chemistry.tick),int(owner.moe_cortex.global_clock_tick));token=sidecar.begin_tick() if sidecar is not None else None
                out=orig_tick(life,owner,*args,**kwargs)
                if sidecar is not None:
                    actual_observed=(token,out,tuple(out.zone_event_frames)[0]);sidecar.observe_tick(token,out);actual_observed=None
                post=(int(owner.chemistry.tick),int(owner.moe_cortex.global_clock_tick));self.assertEqual(post,(pre[0]+1,pre[1]+1))
                hs=[]
                for f in out.zone_event_frames:
                    chem=f.chemistry;self.assertIsNotNone(chem);self.assertEqual(chem.tick_id,f.tick_id)
                    self.assertNotIn(f.tick_id,frames)
                    spike=(f.spikes_by_zone!=0).sum(dim=(1,2));tags=f.mesh_final_source
                    zcounts={int(z):(int(spike[z]),int((tags==z).sum()),float(chem.zone_state[z,0]),float(chem.zone_state[z,1])) for z in f.active_zone_ids}
                    frames[f.tick_id]=(tuple(map(int,f.active_zone_ids)),zcounts)
                    hs.append((f.tick_id,data_sha256((f.zone_weights,f.spikes_by_zone,f.mesh_activity,f.mesh_final_source,f.zone_afferents,f.router_input)),data_sha256((chem.tick_id,chem.phase,chem.zone_state,chem.global_state,chem.reference_state,chem.mesh_phasic_da_enabled))))
                c=owner.chemistry;tick_rows.append((pre,post,tuple(hs),data_sha256((c.zone_atp,c.zone_ado,c.zone_load,c.phase,c.time_ms))))
                return out
            def watch_finish(w,out):
                # Actual immutable stock activation, not a reconstruction
                # from chemistry after the window or receipt hashes alone.
                plans.append(w.plan);ends.append(int(w.session.owner.chemistry.tick));return orig_finish(w,out)
            def watch_predict(obj,out,ids,*a,**kw):
                score=orig_predict(obj,out,ids,*a,**kw)
                if obj is loop:
                    self.assertTrue(torch.isfinite(score).all());self.assertEqual(score.numel(),len(ids))
                    score_rows.append((tuple(map(int,ids)),data_sha256(score),int(score.argmax()),float(score.max()),bool(obj.last_spike_nonzero)))
                return score
            with patch.object(type(core.life),'tick',watch_tick),patch.object(RoleWindow,'finish',watch_finish),patch.object(L,'predict',watch_predict):
                with role_session(core,bank,view=view,lease=lease,mode=mode,budget=budget,max_gain=MAX_GAIN,record_dendrites=False) as receipt:
                    if observe:
                        cut=PhysicalSessionCut(FIXTURE,object(),object(),core,bank,1,int(core.chemistry.tick),bank.revision,lease.h.fingerprint,lease.lineage,lease.context_epoch)
                        def qualify(c,t):return c is cut and c.owner is core and c.bank is bank and int(core.chemistry.tick)==int(core.moe_cortex.global_clock_tick)==t
                        def frame_auth(c,token,out,frame):return c is cut and actual_observed is not None and all(x is y for x,y in zip(actual_observed,(token,out,frame)))
                        sidecar=PhysicalWindowSidecar(owner=core,bank=bank,view=view,lease=lease,cut=cut,qualify_cut=qualify,authenticate_frame=frame_auth,max_ticks=128,allow_fixture=True)
                    result=core.pure_neural_generate_response(prompts[query],max_tokens=3,enable_active_inference=False,mesh_recovery_extra_windows=recovery)
                    events=tuple(port._SESSION.get().events)
                    if sidecar is not None:
                        if tamper=='duplicate-stock-event':
                            # Disposable receipt-only mutation after real read,
                            # never manufacture or modify a physical Event.
                            port._SESSION.get().events.append(port._SESSION.get().events[0])
                        audit=sidecar.seal()
            used=int(core.chemistry.tick)-clock[0];self.assertEqual(len(tick_rows),used);self.assertEqual(len(frames),used);self.assertLessEqual(used,128)
            self.assertEqual(len(plans),len(receipt));self.assertEqual(len(ends),len(receipt));self.assertEqual(bank.fingerprint(),bank_pin);self.assertEqual(weights(),weight_pin)
            self.assertEqual(core.chemistry.tick,core.moe_cortex.global_clock_tick)
            self.assertTrue(score_rows)
            deliveries=[];event_rows=[];plan_pins=[];actual_role_ticks=0;receipt_role_frames=0;raw_local_eventful=0;raw_local_spikes=0;raw_local_tags=0;event_missing_rows=0;all_zone_eventful=sum(n>0 and m>0 for _,counts in frames.values() for n,m,atp,ado in counts.values())
            for w,a,end in zip(receipt,plans,ends):
                stock=plan_role_read(view,lease,a);self.assertFalse(stock.deferred);self.assertEqual(stock.operator_calls,0)
                self.assertEqual(w['activation_source'],event.source);self.assertEqual(w['resonances'],[dict(record=r.address.key,role=r.address.role,zone=r.zone,geometry=digest(r.lane.values)) for r in stock.routes])
                self.assertEqual(tuple(r.address.role for r in stock.routes),ROLES)
                self.assertTrue(all((r.address.key,r.address.event,r.address.page_sha)==(page.key,event.key,page.fingerprint) for r in stock.routes))
                self.assertEqual(w['deferred'],[]);self.assertEqual(w['operator_calls'],0)
                plan_pins.append((a.source,a.zones,a.weights,a.energy,a.features.shape,a.features.dtype.str,a.features.tobytes()))
                actual_role_ticks+=end-w['start'];receipt_role_frames+=len(w['frames'])
                self.assertTrue(all(w['start']<f['tick']<=end for f in w['frames']))
                local=tuple((a0,e) for a0,e in events if w['start']<e.tick<=end)
                self.assertTrue(all(a0 is a for a0,e in local))
                seen={(e.tick,e.zone):e for a0,e in local};self.assertEqual(len(seen),len(local))
                for row in w['deliveries']:
                    t,z=row['tick'],row['zone'];routes=tuple(r for r in stock.routes if r.zone==z)
                    self.assertTrue(routes);r=routes[(t-w['start']-1+5*w['position']+3*z)%len(routes)]
                    self.assertEqual((row['record'],row['kind'],row['tile'],row['geometry'],row['lane_count']),(r.address.key,r.address.role,r.lane.index,digest(r.lane.values),len(routes)))
                    self.assertEqual(row['record'],page.key);self.assertIn(z,frames[t][0]);dose=float(row['dose'])
                    if dose>0:
                        want=row['base_norm']*min(MAX_GAIN,bank.gain(z))*min(row['energy'],a.energy[z])*r.lane.weight
                        self.assertTrue(math.isclose(dose,want,rel_tol=1e-7,abs_tol=1e-12));self.assertNotEqual(row['base'],row['afferent'])
                    else:self.assertEqual(row['base'],row['afferent'])
                    n,m,atp,ado=frames[t][1][z]
                    raw_local_eventful+=int(n>0 and m>0);raw_local_spikes+=n;raw_local_tags+=m
                    e=seen.get((t,z))
                    if e is None:event_missing_rows+=1
                    if e is not None:
                        self.assertEqual((e.spikes,e.mesh_tags),(n,m));self.assertEqual(e.source,event.source)
                        self.assertTrue(math.isclose(e.energy,max(0.,min(1.,atp*(1-ado))),rel_tol=1e-12,abs_tol=1e-12))
                        self.assertEqual(e.local_delivery,(dose>0 or mode=='observe'))
                        self.assertEqual(e.read_record,'observed_source' if mode=='observe' else page.key)
                        event_rows.append((w['position'],t,z,e.spikes,e.mesh_tags,e.energy,e.local_delivery))
                    deliveries.append(dict(position=w['position'],start=w['start'],ca3=w['ca3'],tick=t,zone=z,role=row['kind'],base=row['base'],dose=dose,geometry=row['geometry'],spikes=n,tags=m,atp=atp,ado=ado))
                self.assertTrue(all((e.tick,e.zone) in {(r['tick'],r['zone']) for r in w['deliveries']} for a0,e in local))
            # Exact stock scores, full *fixture* output vocabulary only. No
            # claim about GPT-2 assets or natural EOS semantic success.
            out=dict(result);out.pop('latency_ms',None)
            counts=dict(ticks=used,frames=len(frames),windows=len(receipt),actual_role_ticks=actual_role_ticks,receipt_role_frames=receipt_role_frames,rows=len(deliveries),raw_local_eventful=raw_local_eventful,raw_local_spikes=raw_local_spikes,raw_local_tags=raw_local_tags,all_zone_eventful=all_zone_eventful,event_missing_rows=event_missing_rows,positive=sum(r['dose']>0 for r in deliveries),dose=sum(r['dose'] for r in deliveries),events=len(events),eventful=sum(e.local_delivery and e.spikes>0 and e.mesh_tags>0 for a,e in events),local_spikes=sum(e.spikes for a,e in events),local_mesh_tags=sum(e.mesh_tags for a,e in events),score_eventful=sum(r[-1] for r in score_rows),score_rows=len(score_rows),score_widths=tuple(sorted({len(r[0]) for r in score_rows})),output_tokens=result['generated_tokens_count'],natural_eos=result['stopped_naturally_by_son_eos'],finish=result['generation_finish_reason'],recovery_used=result.get('mesh_recovery',{}).get('extra_windows_used',0))
            semantic=dict(selected=result['selected_decoder_decision_token_ids'],output=result['pure_weight_generated_response'],finish=result['generation_finish_reason'])
            if semantic['finish'] in ('no_mesh_event','token_budget'):
                self.assertFalse(result['stopped_naturally_by_son_eos']);self.assertFalse(result['eos_selected'])
            # Sidecar separately verifies all actual rows, original stock
            # Event subset, and explicitly refuses to bless production association.
            if audit is not None:
                self.assertEqual((audit.session_ticks,audit.observed_role_ticks,audit.delivery_rows,audit.positive_dose_rows,audit.stock_frame_rows,audit.stock_event_rows,audit.missing_stock_event_rows,audit.raw_local_eventful_rows),
                    (used,actual_role_ticks,len(deliveries),counts['positive'],receipt_role_frames,len(events),event_missing_rows,raw_local_eventful))
                self.assertTrue(audit.raw_coverage_complete);self.assertEqual(audit.stock_event_coverage_complete,event_missing_rows==0)
                self.assertFalse(audit.production_association_permitted);self.assertFalse(audit.execution_permitted)
            return dict(counts=counts,semantic=semantic,deliveries=deliveries,event_rows=event_rows,scores=score_rows,tick_rows=tick_rows,audit=audit,final_state=core.export_runtime_state(),pins=dict(ticks=data_sha256(tick_rows),receipts=data_sha256(receipt),events=data_sha256([asdict(e) for a,e in events]),scores=data_sha256(score_rows),plans=data_sha256(plan_pins),output=data_sha256(out),final=data_sha256(core.export_runtime_state())))
        # Zero-tick admission/one-use rejection controls inside real paused
        # stock scope, not fabricated native frame objects.
        with role_session(core,bank,view=view,lease=leases[0],mode='CB',budget=2,record_dendrites=False):
            c=PhysicalSessionCut(FIXTURE,object(),object(),core,bank,1,clock[0],bank.revision,leases[0].h.fingerprint,leases[0].lineage,leases[0].context_epoch)
            def side(cut=c,auth=None,frame_auth=lambda *a:True,allow=True,max_ticks=128):
                return PhysicalWindowSidecar(owner=core,bank=bank,view=view,lease=leases[0],cut=cut,qualify_cut=auth or (lambda x,t:x is c and t==clock[0]),authenticate_frame=frame_auth,max_ticks=max_ticks,allow_fixture=allow)
            for bad in (replace(c,owner=object()),replace(c,bank=object()),replace(c,source='f'*64),replace(c,bank_revision=c.bank_revision+1),replace(c,start_tick=c.start_tick+1),replace(c,context_epoch=c.context_epoch+1),replace(c,clock_incarnation=None)):
                with self.assertRaises(ValueError):side(bad)
            with self.assertRaises(ValueError):side(auth=lambda *a:False)
            with self.assertRaises(ValueError):side(frame_auth=None)
            with self.assertRaises(ValueError):side(allow=False)
            with self.assertRaises(ValueError):side(max_ticks=0)
            observer=side();token=observer.begin_tick()
            with self.assertRaises(ValueError):observer.begin_tick()
            with self.assertRaises(ValueError):observer.seal()
            observer=side();token=observer.begin_tick()
            with self.assertRaises(ValueError):observer.observe_tick(object(),None)
            with self.assertRaises(ValueError):observer.seal()
        parent_check()
        RECOVERY=(0,2,5);results={};comparisons=[];actual_ticks=sum(m['ticks'] for m in train)
        self.assertFalse(core.life.cfg.language_full_window)
        # Full snapshot includes transient apical pointer-stamps; if a raw
        # post-state differs, localize exactly rather than claim byte parity.
        def differences(x,y,path=(),out=None):
            if out is None:out=[]
            if data_sha256(x)==data_sha256(y):return out
            if type(x) is dict and type(y) is dict and x.keys()==y.keys():
                for k in x:differences(x[k],y[k],path+(k,),out)
            elif type(x) in (tuple,list) and type(y) is type(x) and len(x)==len(y):
                for i,(u,v) in enumerate(zip(x,y)):differences(u,v,path+(i,),out)
            else:
                self.assertTrue(type(x) is int and type(y) is int and len(path)==7 and path[:4]==('core','_apical_episode_cache','memory_stamp','items') and type(path[4]) is int and path[5]=='items' and path[6] in (1,2),path)
                out.append(path)
            return out
        for query in range(2):
            for recovery in RECOVERY:
                for arm,source_index,mode in (('matched',query,'CB'),('other',1-query,'CB'),('zero_observe',query,'observe')):
                    a=run(query,source_index,mode,recovery,False);actual_ticks+=a['counts']['ticks'];restore()
                    b=run(query,source_index,mode,recovery,True);actual_ticks+=b['counts']['ticks'];restore()
                    aa=a.pop('final_state');bb=b.pop('final_state');dif=differences(aa,bb)
                    self.assertEqual(a.pop('audit'),None);audit=b.pop('audit')
                    # No physical or output state change from observer. Raw
                    # final allocation-stamp mismatch retained separately.
                    self.assertEqual({k:v for k,v in a.items() if k!='pins'},{k:v for k,v in b.items() if k!='pins'})
                    self.assertEqual({k:v for k,v in a['pins'].items() if k!='final'},{k:v for k,v in b['pins'].items() if k!='final'})
                    self.assertEqual(a['pins']['final']==b['pins']['final'],not dif)
                    comparisons.append(dict(query=query,recovery=recovery,arm=arm,physical_output_exact=True,raw_post_equal=not dif,allocator_only_differences=len(dif),audit=asdict(audit)))
                    results[query,recovery,arm]=b['counts']
        parent_check()
        totals={k:sum(r[k] for r in results.values()) for k in ('ticks','actual_role_ticks','receipt_role_frames','rows','positive','events','event_missing_rows','raw_local_eventful','eventful','score_rows','score_eventful','output_tokens')}
        # Separate real read followed by duplicate *existing* Event receipt
        # tamper. Not part of 384-row matched coverage denominator.
        with self.assertRaisesRegex(ValueError,'orphan or replayed stock Event'):
            run(0,0,'CB',0,True,tamper='duplicate-stock-event')
        rejected_read_ticks=int(core.chemistry.tick)-clock[0]
        self.assertEqual(rejected_read_ticks,6);restore();parent_check()
        print('GOA_STOCK_SIDECAR_COMPARISONS',comparisons)
        print('GOA_STOCK_SIDECAR_END',dict(actual_total_ticks=actual_ticks,extra_rejected_read_ticks=rejected_read_ticks,zero_tick_negative_controls=15,duplicate_actual_event_refused=True,sidecar=totals,baseline=totals,exact_parent=True,physical_output_equal_arms=len(comparisons),raw_post_equal_arms=sum(r['raw_post_equal'] for r in comparisons),all_raw_coverage=True,production_association_permitted=False,execution_permitted=False))
