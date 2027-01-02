"""Actual public max_tokens=0 query prep, then one stock component-only read window. No decoder or GOA execution."""
import importlib.util,os,sys,unittest,random,math
from pathlib import Path
from dataclasses import asdict
from unittest.mock import patch

@unittest.skipUnless(os.environ.get('GOA_RUN_STOCK_NATIVE')=='1','opt-in stock CPU runtime test; set GOA_RUN_STOCK_NATIVE=1')
class StockPostprepSingleWindowOptional(unittest.TestCase):
    def test_postprep_single_component_window(self):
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
        print('GOA_STOCK_POSTPREP_ACQUISITION',train)
        self.assertEqual(len(acquired),2,'two predeclared actual acquisitions required; no retries')
        self.assertEqual(acquired[0][0].zone,acquired[1][0].zone,'same-zone acquisition refused; retain both acquisition results')
        self.assertNotEqual(acquired[0][1].source,acquired[1][1].source);self.assertNotEqual(acquired[0][1].key,acquired[1][1].key)
        core.configure_online_learning(enabled=False);view=CoordinateView(core,bank)
        leases=tuple(view.compose(*(view.address(p.key,r) for r in ROLES)) for p,e,h in acquired)
        parent=core.export_runtime_state();parent_pin=data_sha256(parent)
        bank_pin=bank.fingerprint();weights=lambda:data_sha256(export_native_bundle(core)['weights']);weight_pin=weights()
        orig_prepare=type(core)._prepare_language_query
        loop=core.spiking_language_loop;orig_predict=type(loop).predict
        compare=[];allarms=[];gate=lambda a,b:math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-12)
        zone=acquired[0][0].zone
        for query,prompt in enumerate(prompts):
            core.load_runtime_state(parent,remove_missing_attributes=True)
            self.assertEqual(data_sha256(core.export_runtime_state()),parent_pin)
            q=[];pred=[];start=core.chemistry.tick
            def watchprep(obj,*args,**kw):
                result=orig_prepare(obj,*args,**kw)
                if obj is core:q.append(result[0].detach().clone())
                return result
            def watchpredict(obj,*args,**kw):
                if obj is loop:pred.append(1)
                return orig_predict(obj,*args,**kw)
            with patch.object(type(core),'_prepare_language_query',watchprep),patch.object(type(loop),'predict',watchpredict):
                result=core.pure_neural_generate_response(prompt,max_tokens=0,enable_active_inference=False)
            self.assertEqual(len(q),1);self.assertEqual(q[0].numel(),64);self.assertEqual(pred,[])
            self.assertEqual(result['generated_tokens_count'],0);self.assertFalse(result['stopped_naturally_by_son_eos'])
            self.assertEqual(core.chemistry.tick-start,2)
            prepared=core.export_runtime_state();prepared_pin=data_sha256(prepared)
            cue_pin=port._hash_tensor(q[0]);clock=core.chemistry.tick
            def current():
                self.assertEqual(data_sha256(core.export_runtime_state()),prepared_pin)
                self.assertEqual(port._hash_tensor(q[0]),cue_pin);self.assertEqual(bank.fingerprint(),bank_pin);self.assertEqual(weights(),weight_pin)
                self.assertEqual((core.chemistry.tick,core.moe_cortex.global_clock_tick),(clock,clock))
            def plan_sig(p):return (p.zones,p.weights,p.energy,p.source,p.features.tobytes())
            pin=[];wts=[];en=[]
            for lease in leases:
                current()
                with role_session(core,bank,view=view,lease=lease,mode='CB',budget=1,max_gain=.1,record_dendrites=False):
                    with port.knowledge_window(core,q[0],0) as pending:
                        p=pending.plan;self.assertEqual(p.zones,(zone,));stock=plan_role_read(view,lease,p)
                        self.assertEqual(len(stock.routes),3);self.assertFalse(stock.deferred)
                        pin.append(plan_sig(p));wts.append(p.weights[0]);en.append(p.energy[zone])
                current()
            self.assertEqual(en[0],en[1]);cap=min(.1,bank.gain(zone));target=cap*min(wts);caps=tuple(min(cap,target/w) for w in wts)
            self.assertTrue(gate(caps[0]*wts[0],caps[1]*wts[1]))
            print('GOA_STOCK_POSTPREP_PLAN',dict(query=query,prep_ticks=2,clock=clock,weights=wts,energy=en,gain_caps=caps,coefficient=target))
            arms={}
            for arm,src,mode in [('matched',query,'CB'),('other',1-query,'CB'),('zero',query,'observe'),('repeat',query,'CB')]:
                core.load_runtime_state(prepared,remove_missing_attributes=True);current()
                lease=leases[src];page,event,h=acquired[src];norms={}
                original=RoleWindow.afferent
                def observe(w,z,x,tick):
                    before=len(w.delivered);out=original(w,z,x,tick)
                    if len(w.delivered)>before:
                        row=w.delivered[-1];self.assertEqual(row['base'],port._hash_tensor(x));self.assertEqual(row['afferent'],port._hash_tensor(out))
                        norms[tick,z]=float((out.detach().to(torch.float64)-x.detach().to(torch.float64)).norm())
                    return out
                with patch.object(RoleWindow,'afferent',observe):
                    with role_session(core,bank,view=view,lease=lease,mode=mode,budget=1,max_gain=caps[src],record_dendrites=False) as receipt:
                        with port.knowledge_window(core,q[0],0) as pending:
                            p=pending.plan;self.assertEqual(plan_sig(p),pin[src]);stock=plan_role_read(view,lease,p)
                            self.assertEqual(core.chemistry.tick,clock)
                            out=core.life.present(core,q[0],plastic_override=False,hippocampal_learning_override=False,dwell_refractory_continuation=False)
                            pending.finish(out)
                        events=tuple(port._SESSION.get().events)
                self.assertEqual(core.chemistry.tick-clock,4);self.assertEqual(len(receipt),1)
                self.assertEqual(weights(),weight_pin);self.assertEqual(bank.fingerprint(),bank_pin)
                w,=receipt;self.assertEqual(w['activation_source'],event.source);self.assertEqual(w['start'],clock)
                self.assertEqual(len(w['frames']),4);self.assertEqual(len(w['deliveries']),4)
                frames={f.tick_id:f for f in out.zone_event_frames};self.assertEqual(len(frames),4)
                seen={(e.tick,e.zone):e for a,e in events};self.assertEqual(len(seen),4)
                self.assertTrue(all(a is p for a,e in events))
                rows=[]
                for row in w['deliveries']:
                    t,z=row['tick'],row['zone'];self.assertEqual(z,zone)
                    route=stock.routes[(t-w['start']-1+3*z)%len(stock.routes)]
                    self.assertEqual((row['record'],row['kind'],row['geometry']),(page.key,route.address.role,digest(route.lane.values)))
                    dose=row['dose'];norm=norms[t,z]
                    want=row['base_norm']*caps[src]*min(row['energy'],p.energy[z])*route.lane.weight
                    if mode=='observe':self.assertEqual((dose,norm),(0.,0.))
                    else:self.assertGreater(dose,0);self.assertTrue(gate(dose,want))
                    f=frames[t];n=int((f.spikes_by_zone[z]!=0).sum());m=int((f.mesh_final_source==z).sum())
                    e=seen[t,z];self.assertEqual((e.spikes,e.mesh_tags,e.source),(n,m,event.source))
                    self.assertEqual(e.local_delivery,True)
                    rows.append(dict(key=(w['start'],w['ca3'],t,z,row['kind'],row['base']),dose=dose,norm=norm,geometry=row['geometry'],afferent=row['afferent'],spikes=n,tags=m,energy=e.energy))
                arms[arm]=rows
                allarms.append(dict(query=query,arm=arm,ticks=4,rows=len(rows),events=len(events),eventful=sum(r['spikes']>0 and r['tags']>0 for r in rows),spikes=sum(r['spikes'] for r in rows),tags=sum(r['tags'] for r in rows),dose=sum(r['dose'] for r in rows),norm=sum(r['norm'] for r in rows)))
            self.assertEqual(arms['matched'],arms['repeat'])
            aa={r['key']:r for r in arms['matched']};bb={r['key']:r for r in arms['other']};common=aa.keys()&bb.keys()
            rel=lambda a,b:abs(a-b)/max(a,b)
            scalar=[rel(aa[k]['dose'],bb[k]['dose']) for k in sorted(common)]
            realized=[rel(aa[k]['norm'],bb[k]['norm']) for k in sorted(common)]
            joint=[k for k in common if gate(aa[k]['dose'],bb[k]['dose']) and gate(aa[k]['norm'],bb[k]['norm'])]
            eventful=sum(aa[k]['spikes']>0 and aa[k]['tags']>0 and bb[k]['spikes']>0 and bb[k]['tags']>0 for k in joint)
            compare.append(dict(query=query,common=len(common),scalar_matches=sum(x<=1e-7 for x in scalar),realized_matches=sum(x<=1e-7 for x in realized),joint=len(joint),both_eventful=eventful,scalar_relative=scalar,realized_relative=realized,causal=(len(joint)==4 and eventful>0)))
        print('GOA_STOCK_POSTPREP_ARMS',allarms)
        print('GOA_STOCK_POSTPREP_COMP',compare)
