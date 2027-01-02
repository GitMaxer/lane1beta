"""One preregistered fresh-only stock guard-lesson diagnostic.

Compare unchanged actual HMT14 owners, same initial seeds/weight pins and
exact third lesson/wave_idx against already locked third-after-two negative.
Distinct native histories and bank occupancy, descriptive only. No HKB or
GOA source commit, no native physiology changes, no repeated/tuned lessons.
"""
import json,os,random,importlib.util,unittest,tempfile
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256

SEEDS=(20270102,20270103,20270104)
PROMPT=(2,6)
ANSWER=(3,5,7,1,4,2,6)
MAX_TICKS=128

@unittest.skipUnless(os.environ.get('GOA_RUN_STOCK_NATIVE')=='1','opt-in stock CPU runtime test; set GOA_RUN_STOCK_NATIVE=1')
class StockGuardFreshControlOptional(unittest.TestCase):
    def test_exact_fresh_third_lesson(self):
        if importlib.util.find_spec('torch') is None:self.skipTest('PyTorch CPU runtime unavailable')
        import torch,numpy as np
        from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture
        from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair
        from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,digest
        from ziwago.memory import native_knowledge_port as port
        from ziwago.organism.trainer_handoff import data_sha256
        from ziwago.organism.native_slot_bundle import export_native_bundle
        self.assertEqual(sha256(Path(fixture.__file__).read_bytes()).hexdigest(),'93fd6a5d320b4a34945796d43c662f0f6441bfa17596de5fb8d313aa9fdcbee0')
        comparator=Path(os.environ.get('GOA_STOCK_LEARNED_LAW_RESULTS',str(Path(__file__).with_name('STOCK_LEARNED_LAW_THREE_SOURCE_RESULTS.json'))))
        if not comparator.is_file():self.skipTest('locked third-after-two comparator metadata required')
        old={r['seed']:r for r in json.loads(comparator.read_text())['panel']}
        self.assertEqual(tuple(old),SEEDS)
        outcomes=[]
        for seed in SEEDS:
            with tempfile.TemporaryDirectory(prefix='goa-fresh-guard-') as td:
                root=Path(td);(root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in range(9)}));(root/'merges.txt').write_text('#version: 0.2\n')
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1)
                owner=fixture.owner(seed,root);bank=NativeKnowledgeCore(2,Layout(),capacity=3)
                # Compare actual initial stock weights/cortical payload, not
                # merely equal seed label; don't substitute an unequal owner.
                pins=dict(initial_fixture_weight_sha=fixture.weight_sha(owner),
                          initial_native_weights_sha=data_sha256(export_native_bundle(owner)['weights']),
                          initial_cortical_payload_sha=data_sha256(owner.moe_cortex.export_state_dict()))
                exact=all(old[seed][k]==v for k,v in pins.items())
                self.assertEqual(owner.life.cfg.ticks_per_token,1)
                row=dict(seed=seed,**pins,exact_initial_physics=exact,prior_third_ticks=old[seed]['lessons'][2]['ticks'],
                         prior_third_events=old[seed]['lessons'][2]['events'],prior_third_eventful=old[seed]['lessons'][2]['eventful'],
                         prior_third_updates=old[seed]['lessons'][2]['updates'],prior_third_status=old[seed]['lessons'][2]['stock_status'],
                         fresh=True,wave_idx=3,fixture_only=True,no_HKB_commit=True,GOA_firing=False)
                outcomes.append(row)
                if not exact:
                    row.update(outcome='initial_reference_mismatch',ticks=0,actual_tick_calls=0)
                    print('GOA_STOCK_FRESH_GUARD',json.dumps(row,sort_keys=True),flush=True);continue
                v=sum((owner.get_vec64(j) for j in PROMPT)).detach().cpu().numpy()
                source=HarmonicCode.from_fields(bank.layout,tuple(v[s] for s in bank.layout.slices[:3]))
                canonical=np.ascontiguousarray(np.concatenate(source.fields),dtype='<f4')
                self.assertEqual(digest(canonical),source.fingerprint)
                self.assertEqual(source.fingerprint,old[seed]['lessons'][2]['canonical_source_fingerprint'])
                row.update(raw_cue_sha=digest(v),raw_cue_range=(float(v.min()),float(v.max())),
                           canonical_source_fingerprint=source.fingerprint,canonical_cue_range=(float(canonical.min()),float(canonical.max())))
                captures=[];missing=[];ticks=[];real_finish=port.Window.finish;real_tick=type(owner.life).tick
                def observe_tick(life,core,*a,**kw):
                    if core is owner:
                        if len(ticks)>=MAX_TICKS:raise RuntimeError('predeclared fresh-guard stock tick cap')
                        ticks.append(int(core.chemistry.tick))
                    return real_tick(life,core,*a,**kw)
                def observe_finish(win,out):
                    if win.session.owner is not owner or win.session.core is not bank:return real_finish(win,out)
                    n=len(win.session.events);result=real_finish(win,out)
                    for a,e in win.session.events[n:]:
                        ds=tuple(d for d in win.delivered if (d['tick'],d['zone'])==(e.tick,e.zone))
                        fs=tuple(f for f in out.zone_event_frames if f.tick_id==e.tick)
                        logs=tuple(f for f in win.frame_rows if f['tick']==e.tick)
                        if len(ds)!=1 or len(fs)!=1 or len(logs)!=1:
                            missing.append(e);continue
                        d,=ds;f,=fs;log,=logs
                        if f.chemistry is None or f.chemistry.tick_id!=f.tick_id:
                            missing.append(e);continue
                        atp,ado=(float(x) for x in f.chemistry.zone_state[e.zone,:2]);energy=float(np.clip(atp*(1-ado),0,1))
                        ns=int((f.spikes_by_zone[e.zone]!=0).sum());nm=int((f.mesh_final_source==e.zone).sum())
                        hashes=tuple(port._hash_tensor(x) for x in (f.spikes_by_zone,f.mesh_activity,f.mesh_final_source))
                        if (ns,nm)!=(e.spikes,e.mesh_tags) or energy!=e.energy or hashes!=(log['spikes'],log['mesh'],log['final_source']):
                            missing.append(e);continue
                        rr=dict(tick=e.tick,zone=e.zone,spikes=ns,mesh=nm,atp=atp,ado=ado,energy=energy,
                                plan_energy=a.energy[e.zone],local_delivery=e.local_delivery,active_zone=e.zone in a.zones,
                                actual_record=d['record'],kind=d['kind'],tile=d['tile'],dose=d['dose'],
                                geometry_sha=d['geometry'],base_sha=d['base'],afferent_sha=d['afferent'],frame_hashes=hashes,
                                event_key=e.key,event_read_record=e.read_record,
                                eligible=bool(ns and nm and e.local_delivery and e.energy>=bank.min_energy and e.zone in a.zones))
                        captures.append((a,e,rr))
                    return result
                start=int(owner.chemistry.tick)
                with patch.object(type(owner.life),'tick',observe_tick),patch.object(port.Window,'finish',observe_finish):
                    with owner.native_knowledge_session(bank,source,mode='observe',budget=2) as session:
                        stats=owner.train_wave_with_neuromodulator_reward([TokenizedDialogPair('diagnostic-fixture',list(PROMPT),list(ANSWER),2.5)],wave_idx=3)
                used=int(owner.chemistry.tick)-start;updates=int(stats.get('spiking_token_updates',0))
                row.update(ticks=used,actual_tick_calls=len(ticks),events=len(session.events),actual_frame_captures=len(captures),
                           incomplete_frames=len(missing),spiking_token_updates=updates,min_energy=bank.min_energy,
                           eventful=sum(e.local_delivery and e.spikes>0 and e.mesh_tags>0 for a,e in session.events),
                           spike_positive=sum(e.spikes>0 for a,e in session.events),mesh_positive=sum(e.mesh_tags>0 for a,e in session.events),
                           local_delivery=sum(e.local_delivery for a,e in session.events),
                           actual_eligible=sum(q['eligible'] for a,e,q in captures),rows=[q for a,e,q in captures])
                print('GOA_STOCK_FRESH_GUARD_LESSON',json.dumps(row,sort_keys=True),flush=True)
                self.assertEqual(used,len(ticks));self.assertLessEqual(used,MAX_TICKS);self.assertEqual(owner.chemistry.tick,owner.moe_cortex.global_clock_tick)
                # EXACT SAME ordinary stock acquisition gate as previous
                # panel; no forcing, no HKB commit or source authorization.
                chosen=[];real_acquire=NativeKnowledgeCore.acquire
                def observe_acquire(b,key,h,a,e,**kw):
                    if b is bank:
                        match=tuple(q for aa,ee,q in captures if aa is a and ee is e)
                        chosen.append((key,h,e,match))
                    return real_acquire(b,key,h,a,e,**kw)
                with patch.object(NativeKnowledgeCore,'acquire',observe_acquire):
                    status=session.learn_observed('fresh-third-fixture-page') if updates else 'no_native_update'
                row.update(stock_status=status,acquisition_called=bool(chosen),outcome='fresh_control_measured')
                if chosen:
                    self.assertEqual(len(chosen),1);key,h,e,match=chosen[0]
                    self.assertIs(h,source)
                    row['selected_actual_capture']=match[0] if len(match)==1 else None
                    row['selected_capture_count']=len(match)
                    if status=='acquired':
                        p,=tuple(p for p in bank.pages if p.key==key)
                        self.assertEqual(p.event,e.key)
                        row['actual_page_carrier_match']=p.code.fingerprint==source.fingerprint
                self.assertEqual(owner.chemistry.tick,start+used)
                print('GOA_STOCK_FRESH_GUARD',json.dumps(row,sort_keys=True),flush=True)
        print('GOA_STOCK_FRESH_GUARD_PANEL',json.dumps(outcomes,sort_keys=True))
        self.assertEqual(len(outcomes),3)
        self.assertTrue(all(o['exact_initial_physics'] for o in outcomes),'no substituted owner or invalid initial comparison')
