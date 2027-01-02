"""Predeclared stock source cap-matching control, no GOA/HKB.

Same normal stock observe budget1 acquisitions in one measured zone.
Before any read, compute two fixed *lower-only* public max_gain caps from
actual paused stock role plan weights and documented scalar formula. No
readout-score tuning, physiology changes, dynamic cap or output adjustment.
Keep strict 1e-7 actual stock dose gate plus actual stored y-x norm gate.
"""
import importlib.util,os,sys,unittest,random,math
from pathlib import Path
from dataclasses import asdict
from unittest.mock import patch

@unittest.skipUnless(os.environ.get('GOA_RUN_STOCK_NATIVE')=='1','opt-in stock CPU runtime test; set GOA_RUN_STOCK_NATIVE=1')
class StockDoseMatchingOptional(unittest.TestCase):
    def test_predeclared_actual_plan_gain_control(self):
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
            with core.native_knowledge_session(bank,h,mode='observe',budget=1) as session:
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
        print('GOA_STOCK_DOSE_CONTROL_ACQUISITION',train)
        self.assertEqual(len(acquired),2,'two predeclared actual acquisitions required; no retries')
        self.assertEqual(acquired[0][0].zone,acquired[1][0].zone,'same-zone acquisition refused; retain both acquisition results')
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
        # Before *any* physical readout, observe both actual paused stock
        # plans. Fixed external stock cap is linear only below current bank
        # gain: stock amp=base_norm*min(max_gain,gain[z])*min(E_now,E_plan[z])*w.
        # Equalize cap*w from actual paused plan, lower only, same zone and
        # current energy. No output/tick feedback and no dynamic cap tuning.
        MAX_GAIN=.1;budget=1;zone=acquired[0][0].zone
        base_cap=min(MAX_GAIN,bank.gain(zone));weights_plan=[];energies=[];coeff=[]
        for lease in leases:
            with role_session(core,bank,view=view,lease=lease,mode='CB',budget=budget,max_gain=MAX_GAIN,record_dendrites=False):
                with port.knowledge_window(core,core.get_vec64(1),0) as pending:
                    plan=pending.plan;self.assertEqual(plan.zones,(zone,));stock=plan_role_read(view,lease,plan)
                    self.assertFalse(stock.deferred);self.assertEqual(len(stock.routes),3)
                    w=plan.weights[plan.zones.index(zone)];self.assertTrue(all(r.lane.weight==w for r in stock.routes))
                    weights_plan.append(w);energies.append(plan.energy[zone]);self.assertGreater(w,0)
        parent_check()
        self.assertEqual(energies[0],energies[1]);target=base_cap*min(weights_plan)
        gain_caps=tuple(min(base_cap,target/w) for w in weights_plan)
        coeff=tuple(min(g,bank.gain(zone))*w for g,w in zip(gain_caps,weights_plan))
        self.assertTrue(all(0<g<=base_cap<=bank.gain(zone) and g<=MAX_GAIN for g in gain_caps))
        self.assertTrue(math.isclose(coeff[0],coeff[1],rel_tol=1e-7,abs_tol=1e-12))
        print('GOA_STOCK_DOSE_CONTROL_PREREAD',dict(zone=zone,base_cap=base_cap,bank_gain=bank.gain(zone),weights=tuple(weights_plan),zone_energy=tuple(energies),target_cap_times_weight=target,gain_caps=gain_caps,planned_coefficients=coeff,pre_read_ticks=0))
        def run(query,source_index,mode,recovery):
            parent_check();lease=leases[source_index];page,event,h=acquired[source_index]
            self.assertEqual(view.validate(lease,owner=core,bank=bank).fingerprint,h.fingerprint)
            tick_rows=[];frames={};score_rows=[];plans=[];ends=[];realized={};gain_control=gain_caps[source_index];orig_tick=type(core.life).tick;orig_finish=RoleWindow.finish;orig_afferent=RoleWindow.afferent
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
                    hs.append((f.tick_id,data_sha256((f.zone_weights,f.spikes_by_zone,f.mesh_activity,f.mesh_final_source,f.zone_afferents,f.router_input)),data_sha256((chem.tick_id,chem.phase,chem.zone_state,chem.global_state,chem.reference_state,chem.mesh_phasic_da_enabled)),
                               data_sha256((f.spikes_by_zone,f.mesh_activity,f.mesh_final_source)),data_sha256((f.zone_weights,f.zone_afferents,f.router_input))))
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
            def watch_afferent(w,z,x,tick):
                before=len(w.delivered);out=orig_afferent(w,z,x,tick)
                if len(w.delivered)!=before:
                    self.assertEqual(len(w.delivered),before+1);row=w.delivered[-1];key=(int(tick),int(z));self.assertNotIn(key,realized)
                    self.assertEqual(row['base'],port._hash_tensor(x));self.assertEqual(row['afferent'],port._hash_tensor(out))
                    # Observe the actual dtype-rounded delivered tensor delta,
                    # not a reconstructed theoretical amp or source norm.
                    norm=float((out.detach().to(torch.float64)-x.detach().to(torch.float64)).norm())
                    self.assertTrue(math.isfinite(norm) and norm>=0)
                    if row['dose']==0:self.assertEqual(norm,0.)
                    realized[key]=norm
                return out
            with patch.object(type(core.life),'tick',watch_tick),patch.object(RoleWindow,'finish',watch_finish),patch.object(L,'predict',watch_predict),patch.object(RoleWindow,'afferent',watch_afferent):
                with role_session(core,bank,view=view,lease=lease,mode=mode,budget=budget,max_gain=gain_control,record_dendrites=False) as receipt:
                    result=core.pure_neural_generate_response(prompts[query],max_tokens=3,enable_active_inference=False,mesh_recovery_extra_windows=recovery)
                    events=tuple(port._SESSION.get().events)
            used=int(core.chemistry.tick)-clock[0];self.assertEqual(len(tick_rows),used);self.assertEqual(len(frames),used);self.assertLessEqual(used,128)
            self.assertEqual(len(plans),len(receipt));self.assertEqual(len(ends),len(receipt));self.assertEqual(bank.fingerprint(),bank_pin);self.assertEqual(weights(),weight_pin)
            self.assertEqual(core.chemistry.tick,core.moe_cortex.global_clock_tick)
            self.assertTrue(score_rows)
            deliveries=[];event_rows=[];plan_pins=[];actual_role_ticks=0;receipt_role_frames=0;deferred_roles=0;raw_local_eventful=0;raw_local_spikes=0;raw_local_tags=0;event_missing_rows=0;all_zone_eventful=sum(n>0 and m>0 for _,counts in frames.values() for n,m,atp,ado in counts.values())
            for w,a,end in zip(receipt,plans,ends):
                stock=plan_role_read(view,lease,a);self.assertEqual(stock.operator_calls,0);deferred_roles+=len(stock.deferred)
                self.assertEqual(w['activation_source'],event.source);self.assertEqual(w['resonances'],[dict(record=r.address.key,role=r.address.role,zone=r.zone,geometry=digest(r.lane.values)) for r in stock.routes])
                self.assertEqual(tuple(r.address.role for r in stock.routes),tuple(r for r in ROLES if r in {x.address.role for x in stock.routes}))
                self.assertTrue(all((r.address.key,r.address.event,r.address.page_sha)==(page.key,event.key,page.fingerprint) for r in stock.routes))
                self.assertEqual(w['deferred'],[dict(record=x.key,role=x.role) for x in stock.deferred]);self.assertEqual(w['operator_calls'],0)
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
                        want=row['base_norm']*min(gain_control,bank.gain(z))*min(row['energy'],a.energy[z])*r.lane.weight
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
                    self.assertIn((t,z),realized)
                    deliveries.append(dict(position=w['position'],start=w['start'],ca3=w['ca3'],tick=t,zone=z,role=row['kind'],base=row['base'],afferent=row['afferent'],dose=dose,realized_norm=realized[t,z],cap_times_weight=min(gain_control,bank.gain(z))*r.lane.weight,geometry=row['geometry'],spikes=n,tags=m,atp=atp,ado=ado))
                self.assertTrue(all((e.tick,e.zone) in {(r['tick'],r['zone']) for r in w['deliveries']} for a0,e in local))
            # Exact stock scores, full *fixture* output vocabulary only. No
            # claim about GPT-2 assets or natural EOS semantic success.
            out=dict(result);out.pop('latency_ms',None)
            self.assertEqual(len(realized),len(deliveries))
            counts=dict(ticks=used,frames=len(frames),windows=len(receipt),actual_role_ticks=actual_role_ticks,receipt_role_frames=receipt_role_frames,deferred_roles=deferred_roles,rows=len(deliveries),raw_local_eventful=raw_local_eventful,raw_local_spikes=raw_local_spikes,raw_local_tags=raw_local_tags,all_zone_eventful=all_zone_eventful,event_missing_rows=event_missing_rows,positive=sum(r['dose']>0 for r in deliveries),dose=sum(r['dose'] for r in deliveries),realized_norm_sum=sum(r['realized_norm'] for r in deliveries),events=len(events),eventful=sum(e.local_delivery and e.spikes>0 and e.mesh_tags>0 for a,e in events),local_spikes=sum(e.spikes for a,e in events),local_mesh_tags=sum(e.mesh_tags for a,e in events),score_eventful=sum(r[-1] for r in score_rows),score_rows=len(score_rows),score_widths=tuple(sorted({len(r[0]) for r in score_rows})),output_tokens=result['generated_tokens_count'],natural_eos=result['stopped_naturally_by_son_eos'],finish=result['generation_finish_reason'],recovery_used=result.get('mesh_recovery',{}).get('extra_windows_used',0))
            semantic=dict(selected=result['selected_decoder_decision_token_ids'],output=result['pure_weight_generated_response'],finish=result['generation_finish_reason'])
            if semantic['finish'] in ('no_mesh_event','token_budget'):
                self.assertFalse(result['stopped_naturally_by_son_eos']);self.assertFalse(result['eos_selected'])
            return dict(counts=counts,semantic=semantic,deliveries=deliveries,event_rows=event_rows,scores=score_rows,tick_rows=tick_rows,final_state=core.export_runtime_state(),pins=dict(ticks=data_sha256(tick_rows),receipts=data_sha256(receipt),events=data_sha256([asdict(e) for a,e in events]),scores=data_sha256(score_rows),plans=data_sha256(plan_pins),output=data_sha256(out),final=data_sha256(core.export_runtime_state())))
        # Predeclared one stock recovery cap, not post-hoc duration/energy
        # matching. Both literal queries use same actual page zone, but
        # source-dependent plan weights remain stock values (never tuned).
        recovery=5;results={};comparisons=[];actual_ticks=sum(m['ticks'] for m in train)
        self.assertEqual(core.life.cfg.ticks_per_token,4);self.assertFalse(core.life.cfg.language_full_window)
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
            for arm,source_index,mode in (('matched',query,'CB'),('other',1-query,'CB'),('zero_observe',query,'observe'),('matched_repeat',query,'CB')):
                r=run(query,source_index,mode,recovery);results[query,arm]=r;actual_ticks+=r['counts']['ticks'];restore()
                if mode=='observe':self.assertEqual(r['counts']['positive'],0)
            a=results[query,'matched'];b=results[query,'other'];z=results[query,'zero_observe'];repeat=results[query,'matched_repeat']
            sa=a.pop('final_state');sr=repeat.pop('final_state');dif=differences(sa,sr)
            self.assertEqual({k:v for k,v in a.items() if k!='pins'},{k:v for k,v in repeat.items() if k!='pins'})
            self.assertEqual({k:v for k,v in a['pins'].items() if k!='final'},{k:v for k,v in repeat['pins'].items() if k!='final'})
            self.assertEqual(a['pins']['final']==repeat['pins']['final'],not dif)
            b.pop('final_state');z.pop('final_state')
            apos=[r for r in a['deliveries'] if r['dose']>0];bpos=[r for r in b['deliveries'] if r['dose']>0]
            def key(r,arm):return (r['position'],r['start'],r['ca3'],tuple(arm['semantic']['selected'][:r['position']]),r['tick'],r['zone'],r['role'],r['base'])
            amap={key(r,a):r for r in apos};bmap={key(r,b):r for r in bpos}
            same=set(amap)&set(bmap)
            planned_equal=tuple(k for k in same if math.isclose(amap[k]['cap_times_weight'],bmap[k]['cap_times_weight'],rel_tol=1e-7,abs_tol=1e-12))
            equal=tuple(k for k in same if math.isclose(amap[k]['dose'],bmap[k]['dose'],rel_tol=1e-7,abs_tol=1e-12))
            real_equal=tuple(k for k in same if math.isclose(amap[k]['realized_norm'],bmap[k]['realized_norm'],rel_tol=1e-7,abs_tol=1e-12))
            joint=set(equal)&set(real_equal);actual_equal_eventful=sum((amap[k]['spikes']>0 and amap[k]['tags']>0 and bmap[k]['spikes']>0 and bmap[k]['tags']>0) for k in joint)
            max_rel=max((abs(amap[k]['dose']-bmap[k]['dose'])/max(amap[k]['dose'],bmap[k]['dose']) for k in same),default=None)
            min_rel=min((abs(amap[k]['dose']-bmap[k]['dose'])/max(amap[k]['dose'],bmap[k]['dose']) for k in same),default=None)
            def rels(field):return [abs(amap[k][field]-bmap[k][field])/max(amap[k][field],bmap[k][field]) for k in same if max(amap[k][field],bmap[k][field])>0]
            pc_rel=rels('cap_times_weight');real_rel=rels('realized_norm')
            rounding=[abs(r['dose']-r['realized_norm'])/r['dose'] for r in apos+bpos]
            comparable=len(joint)==len(apos)==len(bpos)>0
            # No source effect claim unless both complete physical slots match
            # exact dose, and actual observed eventfulness exists. No matched
            # zero-dose negative can be a positive-dose causal sham.
            afr=[f for t in a['tick_rows'] for f in t[2]];bfr=[f for t in b['tick_rows'] for f in t[2]]
            self.assertEqual([f[0] for f in afr],[f[0] for f in bfr])
            comparisons.append(dict(query=query,geometry_distinct_common_slots=sum(amap[k]['geometry']!=bmap[k]['geometry'] for k in same),post_port_afferent_distinct_common_slots=sum(amap[k]['afferent']!=bmap[k]['afferent'] for k in same),
                descriptive_spike_mesh_frames_equal=sum(x[3]==y[3] for x,y in zip(afr,bfr)),
                descriptive_chemistry_frames_equal=sum(x[2]==y[2] for x,y in zip(afr,bfr)),
                descriptive_afferent_router_frames_equal=sum(x[4]==y[4] for x,y in zip(afr,bfr)),
                descriptive_stock_local_event_counts_equal=tuple((r[:5]) for r in a['event_rows'])==tuple((r[:5]) for r in b['event_rows']),
                matched_positive=len(apos),other_positive=len(bpos),same_prefix_zone_role_base=len(same),planned_coefficient_equal_slots=len(planned_equal),equal_stock_dose_slots=len(equal),equal_realized_norm_slots=len(real_equal),joint_equal_slots=len(joint),joint_equal_both_eventful=actual_equal_eventful,
                min_relative_stock_dose_mismatch=min_rel,max_relative_stock_dose_mismatch=max_rel,
                min_relative_runtime_coefficient_mismatch=min(pc_rel,default=None),max_relative_runtime_coefficient_mismatch=max(pc_rel,default=None),
                min_relative_realized_norm_mismatch=min(real_rel,default=None),max_relative_realized_norm_mismatch=max(real_rel,default=None),
                max_relative_scalar_vs_stored_norm_error=max(rounding,default=None),causal_comparison_qualified=comparable and actual_equal_eventful>0,
                matched_gain=gain_caps[query],other_gain=gain_caps[1-query],matched_dose=a['counts']['dose'],other_dose=b['counts']['dose'],zero_dose=z['counts']['dose'],matched_realized_norm=a['counts']['realized_norm_sum'],other_realized_norm=b['counts']['realized_norm_sum'],matched_repeat_physical_score_output_exact=True,matched_repeat_raw_final_exact=not dif,
                descriptive_same_score_pins=a['pins']['scores']==b['pins']['scores'],descriptive_same_output=a['semantic']==b['semantic'],
                descriptive_same_zero_score_pins=a['pins']['scores']==z['pins']['scores'],descriptive_same_zero_output=a['semantic']==z['semantic']))
        parent_check()
        print('GOA_STOCK_DOSE_CONTROL_ARMS',{f'{q}:{a}':v['counts'] for (q,a),v in results.items()})
        print('GOA_STOCK_DOSE_CONTROL_COMPARISONS',comparisons)
        print('GOA_STOCK_DOSE_CONTROL_END',dict(actual_total_ticks=actual_ticks,parent_exact=True,acquired_zone=acquired[0][0].zone,source_authority=False,execution_permitted=False,semantic_utility_qualified=False))
