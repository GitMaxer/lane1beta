"""Opt-in stock two-source readout diagnostic, no GOA/HKB association.

Predeclared two stock acquisitions; same exact restored parent for each arm.
Matched-source CB, other-source CB, matched-source zero-dose observe, and
exact repeat of matched-source CB, each on both literal fixture inputs. Only
same actual tick/zone/role/base/prefix/dose comparisons qualify. No synthetic
Event, source reassignment, sham lease, forced zone/tick or semantic claim.
"""
import importlib.util,os,sys,unittest,random,math
from pathlib import Path
from dataclasses import asdict
from unittest.mock import patch

@unittest.skipUnless(os.environ.get('GOA_RUN_STOCK_NATIVE')=='1','opt-in stock CPU runtime test; set GOA_RUN_STOCK_NATIVE=1')
class StockMultiSourceReadoutOptional(unittest.TestCase):
    def test_exact_parent_two_source_readout_and_local_dose_gate(self):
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
        print('GOA_STOCK_MULTISOURCE_READOUT_ACQUISITION',train)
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
        def run(query,source_index,mode):
            parent_check();lease=leases[source_index];page,event,h=acquired[source_index]
            self.assertEqual(view.validate(lease,owner=core,bank=bank).fingerprint,h.fingerprint)
            tick_rows=[];frames={};score_rows=[];plans=[];orig_tick=type(core.life).tick;orig_finish=RoleWindow.finish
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
                plans.append(w.plan);return orig_finish(w,out)
            def watch_predict(obj,out,ids,*a,**kw):
                score=orig_predict(obj,out,ids,*a,**kw)
                if obj is loop:
                    self.assertTrue(torch.isfinite(score).all());self.assertEqual(score.numel(),len(ids))
                    score_rows.append((tuple(map(int,ids)),data_sha256(score),int(score.argmax()),float(score.max()),bool(obj.last_spike_nonzero)))
                return score
            with patch.object(type(core.life),'tick',watch_tick),patch.object(RoleWindow,'finish',watch_finish),patch.object(L,'predict',watch_predict):
                with role_session(core,bank,view=view,lease=lease,mode=mode,budget=budget,max_gain=MAX_GAIN,record_dendrites=False) as receipt:
                    result=core.pure_neural_generate_response(prompts[query],max_tokens=3,enable_active_inference=False)
                    events=tuple(port._SESSION.get().events)
            used=int(core.chemistry.tick)-clock[0];self.assertEqual(len(tick_rows),used);self.assertEqual(len(frames),used);self.assertLessEqual(used,128)
            self.assertEqual(len(plans),len(receipt));self.assertEqual(bank.fingerprint(),bank_pin);self.assertEqual(weights(),weight_pin)
            self.assertEqual(core.chemistry.tick,core.moe_cortex.global_clock_tick)
            self.assertTrue(score_rows)
            deliveries=[];event_rows=[];plan_pins=[]
            for w,a in zip(receipt,plans):
                stock=plan_role_read(view,lease,a);self.assertFalse(stock.deferred);self.assertEqual(stock.operator_calls,0)
                self.assertEqual(w['activation_source'],event.source);self.assertEqual(w['resonances'],[dict(record=r.address.key,role=r.address.role,zone=r.zone,geometry=digest(r.lane.values)) for r in stock.routes])
                self.assertEqual(tuple(r.address.role for r in stock.routes),ROLES)
                self.assertTrue(all((r.address.key,r.address.event,r.address.page_sha)==(page.key,event.key,page.fingerprint) for r in stock.routes))
                self.assertEqual(w['deferred'],[]);self.assertEqual(w['operator_calls'],0)
                plan_pins.append((a.source,a.zones,a.weights,a.energy,a.features.shape,a.features.dtype.str,a.features.tobytes()))
                local=tuple((a0,e) for a0,e in events if w['start']<e.tick<=w['start']+w['ticks'])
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
                    e=seen.get((t,z))
                    if e is not None:
                        n,m,atp,ado=frames[t][1][z]
                        self.assertEqual((e.spikes,e.mesh_tags),(n,m));self.assertEqual(e.source,event.source)
                        self.assertTrue(math.isclose(e.energy,max(0.,min(1.,atp*(1-ado))),rel_tol=1e-12,abs_tol=1e-12))
                        self.assertEqual(e.local_delivery,(dose>0 or mode=='observe'))
                        self.assertEqual(e.read_record,'observed_source' if mode=='observe' else page.key)
                        event_rows.append((w['position'],t,z,e.spikes,e.mesh_tags,e.energy,e.local_delivery))
                    deliveries.append(dict(position=w['position'],start=w['start'],ca3=w['ca3'],tick=t,zone=z,role=row['kind'],base=row['base'],dose=dose,geometry=row['geometry']))
                self.assertTrue(all((e.tick,e.zone) in {(r['tick'],r['zone']) for r in w['deliveries']} for a0,e in local))
            # Exact stock scores, full *fixture* output vocabulary only. No
            # claim about GPT-2 assets or natural EOS semantic success.
            out=dict(result);out.pop('latency_ms',None)
            counts=dict(ticks=used,frames=len(frames),windows=len(receipt),rows=len(deliveries),positive=sum(r['dose']>0 for r in deliveries),dose=sum(r['dose'] for r in deliveries),events=len(events),eventful=sum(e.local_delivery and e.spikes>0 and e.mesh_tags>0 for a,e in events),local_spikes=sum(e.spikes for a,e in events),local_mesh_tags=sum(e.mesh_tags for a,e in events),score_eventful=sum(r[-1] for r in score_rows),score_rows=len(score_rows),score_widths=tuple(sorted({len(r[0]) for r in score_rows})),output_tokens=result['generated_tokens_count'],natural_eos=result['stopped_naturally_by_son_eos'])
            semantic=dict(selected=result['selected_decoder_decision_token_ids'],output=result['pure_weight_generated_response'],finish=result['generation_finish_reason'])
            return dict(counts=counts,semantic=semantic,deliveries=deliveries,event_rows=event_rows,scores=score_rows,final_state=core.export_runtime_state(),pins=dict(ticks=data_sha256(tick_rows),receipts=data_sha256(receipt),events=data_sha256([asdict(e) for a,e in events]),scores=data_sha256(score_rows),plans=data_sha256(plan_pins),output=data_sha256(out),final=data_sha256(core.export_runtime_state())))
        # Predeclare only existing stock paths. Acquired lease forbids the
        # source-only flat sham; never bypass it or normalize delivered dose.
        results={};comparison=[];actual_ticks=sum(m['ticks'] for m in train)
        for query in range(2):
            for arm,source_index,mode in (('matched',query,'CB'),('other',1-query,'CB'),('zero_observe',query,'observe'),('matched_repeat',query,'CB')):
                r=run(query,source_index,mode);results[query,arm]=r;actual_ticks+=r['counts']['ticks'];restore()
                if mode=='observe':self.assertEqual(r['counts']['positive'],0)
                else:self.assertGreater(r['counts']['positive'],0)
            a=results[query,'matched'];b=results[query,'other'];z=results[query,'zero_observe'];repeat=results[query,'matched_repeat']
            # Full final snapshots can differ at documented pointer stamps
            # (id/data_ptr of freshly restored apical-cache tensor), not at
            # any physical or persistent value. Keep the negative full-digest
            # result and verify exact differing paths; no live normalization.
            sa=a.pop('final_state');sr=repeat.pop('final_state')
            diffs=[]
            def differing(x,y,path=()):
                if data_sha256(x)==data_sha256(y):return
                if type(x) is dict and type(y) is dict and x.keys()==y.keys():
                    for k in x:differing(x[k],y[k],path+(k,))
                elif type(x) in (tuple,list) and type(y) is type(x) and len(x)==len(y):
                    for i,(u,v) in enumerate(zip(x,y)):differing(u,v,path+(i,))
                else:
                    self.assertTrue(type(x) is int and type(y) is int and len(path)==7 and
                        path[:4]==('core','_apical_episode_cache','memory_stamp','items') and
                        type(path[4]) is int and path[5]=='items' and path[6] in (1,2),path)
                    diffs.append(path)
            differing(sa,sr)
            self.assertEqual({k:v for k,v in a.items() if k!='pins'},{k:v for k,v in repeat.items() if k!='pins'})
            self.assertEqual({k:v for k,v in a['pins'].items() if k!='final'},{k:v for k,v in repeat['pins'].items() if k!='final'})
            self.assertEqual(a['pins']['final']==repeat['pins']['final'],not diffs)
            b.pop('final_state');z.pop('final_state') # no retained raw snapshots
            apos=[r for r in a['deliveries'] if r['dose']>0];bpos=[r for r in b['deliveries'] if r['dose']>0]
            def key(r,arm):return (r['position'],r['start'],r['ca3'],tuple(arm['semantic']['selected'][:r['position']]),r['tick'],r['zone'],r['role'],r['base'])
            amap={key(r,a):r for r in apos};bmap={key(r,b):r for r in bpos}
            same_prefix=set(amap)&set(bmap)
            equal_dose=tuple(k for k in same_prefix if math.isclose(amap[k]['dose'],bmap[k]['dose'],rel_tol=1e-7,abs_tol=1e-12))
            # Even if scalar sums happen to be close, disjoint source zones
            # are NOT a matched physical intervention. Require every actual
            # positive slot to meet predeclared prefix+zone+role+base+dose.
            comparable=len(equal_dose)==len(apos)==len(bpos)>0
            # Only score parity descriptively; do not infer causal semantic
            # effect when no strict dose match exists.
            row=dict(query=query,matched_positive=len(apos),other_positive=len(bpos),same_prefix_zone_role_base=len(same_prefix),equal_dose_slots=len(equal_dose),causal_comparison_qualified=comparable,
                     matched_dose=a['counts']['dose'],other_dose=b['counts']['dose'],zero_dose=z['counts']['dose'],matched_repeat_physical_score_output_exact=True,matched_repeat_full_final_state_exact=not diffs,allocation_stamp_only_differences=len(diffs),
                     descriptive_same_score_pins=a['pins']['scores']==b['pins']['scores'],descriptive_same_output=a['semantic']==b['semantic'],
                     descriptive_same_observe_score_pins=a['pins']['scores']==z['pins']['scores'])
            comparison.append(row)
        parent_check()
        # This fixture acquired distinct source zones, therefore strictly
        # matched wrong-source A/B must refuse across those local zones.
        self.assertNotEqual(acquired[0][0].zone,acquired[1][0].zone)
        self.assertTrue(all(not r['causal_comparison_qualified'] for r in comparison))
        print('GOA_STOCK_MULTISOURCE_READOUT_ARMS',{f'{q}:{a}':r['counts'] for (q,a),r in results.items()})
        print('GOA_STOCK_MULTISOURCE_READOUT_COMPARISONS',comparison)
        print('GOA_STOCK_MULTISOURCE_READOUT_END',dict(actual_total_ticks=actual_ticks,parent_exact=True,source_authority=False,execution_permitted=False,semantic_utility_qualified=False))
