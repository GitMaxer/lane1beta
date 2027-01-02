"""Stock-only full-window receipt coverage vs legacy on exact parent.

Same fixed recovery arms and parent, with only the documented disposable
stock IntegrationConfig.language_full_window Boolean changed. Compare
actual stock receipt coverage, raw physical trajectories and scores. No
GOA/HKB authority, physiology/weight tuning, or semantic claim.
"""
import importlib.util,os,sys,unittest,random,math
from pathlib import Path
from dataclasses import asdict
from unittest.mock import patch

@unittest.skipUnless(os.environ.get('GOA_RUN_STOCK_NATIVE')=='1','opt-in stock CPU runtime test; set GOA_RUN_STOCK_NATIVE=1')
class StockFullWindowOptional(unittest.TestCase):
    def test_documented_full_window_flag_receipt_coverage(self):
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
        print('GOA_STOCK_FULL_WINDOW_ACQUISITION',train)
        self.assertEqual(len(acquired),2,'two predeclared actual acquisitions required; no retries')
        self.assertNotEqual(acquired[0][1].source,acquired[1][1].source);self.assertNotEqual(acquired[0][1].key,acquired[1][1].key)
        core.configure_online_learning(enabled=False);view=CoordinateView(core,bank)
        leases=tuple(view.compose(*(view.address(p.key,r) for r in ROLES)) for p,e,h in acquired)
        original=core.export_runtime_state();parent=data_sha256(original);bank_pin=bank.fingerprint()
        weights=lambda:data_sha256(export_native_bundle(core)['weights'])
        weight_pin=weights();clock=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
        # Exact expected full-arm snapshot differs from original only at
        # the explicitly predeclared stock Boolean path. Do not mask actual
        # state or claim raw parent equality across different settings.
        self.assertIs(original['core']['life']['attributes']['cfg']['attributes']['language_full_window'],False)
        expected_full=dict(original);root=dict(original['core']);life=dict(root['life']);attrs=dict(life['attributes']);cfg=dict(attrs['cfg']);cfgattrs=dict(cfg['attributes']);cfgattrs['language_full_window']=True
        cfg['attributes']=cfgattrs;attrs['cfg']=cfg;life['attributes']=attrs;root['life']=life;expected_full['core']=root
        full_parent=data_sha256(expected_full);self.assertNotEqual(full_parent,parent)
        def parent_check(full=False):
            self.assertEqual(core.life.cfg.language_full_window,full)
            self.assertEqual(data_sha256(core.export_runtime_state()),full_parent if full else parent);self.assertEqual(weights(),weight_pin);self.assertEqual(bank.fingerprint(),bank_pin)
            self.assertEqual((core.chemistry.tick,core.moe_cortex.global_clock_tick),clock)
        def restore(full=False):
            core.load_runtime_state(original,remove_missing_attributes=True);parent_check(False)
            if full:
                core.life.cfg.language_full_window=True;core.life.cfg.validate_controls();parent_check(True)
        parent_check()
        MAX_GAIN=.1;budget=2
        def run(query,source_index,mode,recovery,full):
            restore(full);parent_check(full);lease=leases[source_index];page,event,h=acquired[source_index]
            self.assertEqual(view.validate(lease,owner=core,bank=bank).fingerprint,h.fingerprint)
            tick_rows=[];frames={};score_rows=[];plans=[];ends=[];orig_tick=type(core.life).tick;orig_finish=RoleWindow.finish
            loop=core.spiking_language_loop;L=type(loop);orig_predict=L.predict
            def watch_tick(life,owner,*args,**kwargs):
                pre=(int(owner.chemistry.tick),int(owner.moe_cortex.global_clock_tick));out=orig_tick(life,owner,*args,**kwargs)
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
                    result=core.pure_neural_generate_response(prompts[query],max_tokens=3,enable_active_inference=False,mesh_recovery_extra_windows=recovery)
                    events=tuple(port._SESSION.get().events)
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
            return dict(counts=counts,semantic=semantic,deliveries=deliveries,event_rows=event_rows,scores=score_rows,tick_rows=tick_rows,pins=dict(ticks=data_sha256(tick_rows),receipts=data_sha256(receipt),events=data_sha256([asdict(e) for a,e in events]),scores=data_sha256(score_rows),plans=data_sha256(plan_pins),output=data_sha256(out),final=data_sha256(core.export_runtime_state())))
        # Exact same preregistered source/query/dose/budget matrix under both
        # supported stock flag values. State byte equality verified against
        # corresponding parent (only exact Boolean differs between parents).
        RECOVERY=(0,2,5);results={};comparisons=[];actual_ticks=sum(m['ticks'] for m in train)
        self.assertEqual(core.life.cfg.ticks_per_token,4)
        for full in (False,True):
            for query in range(2):
                for recovery in RECOVERY:
                    for arm,source_index,mode in (('matched',query,'CB'),('other',1-query,'CB'),('zero_observe',query,'observe')):
                        r=run(query,source_index,mode,recovery,full);results[full,query,recovery,arm]=r;actual_ticks+=r['counts']['ticks'];restore(False)
                        self.assertLessEqual(r['counts']['ticks'],128)
                        if mode=='observe':self.assertEqual(r['counts']['positive'],0)
        parent_check(False)
        for query in range(2):
            for recovery in RECOVERY:
                for arm in ('matched','other','zero_observe'):
                    a=results[False,query,recovery,arm];b=results[True,query,recovery,arm]
                    common=0
                    for x,y in zip(a['tick_rows'],b['tick_rows']):
                        if x!=y:break
                        common+=1
                    common_delivery=0
                    for x,y in zip(a['deliveries'],b['deliveries']):
                        if x!=y:break
                        common_delivery+=1
                    full_physical_equal=(a['tick_rows']==b['tick_rows'])
                    delivery_equal=(a['deliveries']==b['deliveries'])
                    comparisons.append(dict(query=query,recovery=recovery,arm=arm,legacy_ticks=a['counts']['ticks'],full_ticks=b['counts']['ticks'],common_exact_tick_prefix=common,
                        common_exact_delivery_prefix=common_delivery,full_physical_equal=full_physical_equal,delivery_equal=delivery_equal,
                        legacy_actual_rows=a['counts']['rows'],legacy_receipt_events=a['counts']['events'],full_actual_rows=b['counts']['rows'],full_receipt_events=b['counts']['events'],
                        full_receipt_coverage=b['counts']['event_missing_rows']==0 and b['counts']['receipt_role_frames']==b['counts']['actual_role_ticks'],
                        legacy_dose=a['counts']['dose'],full_dose=b['counts']['dose'],score_pins_equal=a['pins']['scores']==b['pins']['scores'],output_equal=a['semantic']==b['semantic']))
        def aggregate(full):
            rows=[r['counts'] for (f,q,d,a),r in results.items() if f==full]
            return {k:sum(r[k] for r in rows) for k in ('ticks','actual_role_ticks','receipt_role_frames','rows','positive','events','event_missing_rows','raw_local_eventful','eventful','score_rows','score_eventful','output_tokens')}
        print('GOA_STOCK_FULL_WINDOW_ARMS',{f'{f}:{q}:{r}:{a}':v['counts'] for (f,q,r,a),v in results.items()})
        print('GOA_STOCK_FULL_WINDOW_COMPARISONS',comparisons)
        print('GOA_STOCK_FULL_WINDOW_END',dict(actual_total_ticks=actual_ticks,legacy=aggregate(False),full=aggregate(True),exact_parent_per_flag=True,only_declared_boolean_changed=True,full_equal_physical_arms=sum(r['full_physical_equal'] for r in comparisons),full_equal_delivery_arms=sum(r['delivery_equal'] for r in comparisons),full_coverage_arms=sum(r['full_receipt_coverage'] for r in comparisons),source_authority=False,execution_permitted=False,semantic_utility_qualified=False))
