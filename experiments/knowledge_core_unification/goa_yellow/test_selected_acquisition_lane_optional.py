"""Actual stock chosen input-versus-old-lane acquisition fixture; no GOA firing."""
import importlib.util,os,sys,unittest,random
from pathlib import Path
from unittest.mock import patch
from dataclasses import replace
from .selected_acquisition_lane import SelectedLane,SelectedAcquisition,verify_selected_acquisition
from .live_cut_guard import FIXTURE

@unittest.skipUnless(os.environ.get('GOA_RUN_STOCK_NATIVE')=='1','opt-in CPU runtime')
class TestSelectedAcquisition(unittest.TestCase):
    def test_actual_selected_lane(self):
        if importlib.util.find_spec('torch') is None:self.skipTest('torch unavailable')
        import numpy as np,torch
        fp=os.environ.get('GOA_STOCK_TEST_DIR')
        if not fp:fp=next((str(p/'tests') for p in Path(__file__).resolve().parents if (p/'tests/test_v19_spiking_language.py').is_file()),None)
        if not fp:self.skipTest('stock fixture unavailable')
        if fp not in sys.path:sys.path.insert(0,fp)
        from test_v19_spiking_language import tiny_core
        from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair
        from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,digest
        from ziwago.memory import native_knowledge_port as port
        from ziwago.organism.trainer_handoff import data_sha256
        random.seed(20261206);np.random.seed(20261206);torch.manual_seed(20261206);torch.set_num_threads(1)
        core=tiny_core();bank=NativeKnowledgeCore(2,Layout(),capacity=2)
        authority,clock=object(),object()
        receipts=[];outcomes=[]
        for i,(prompt,answer) in enumerate((([1,3],[1,2,3,4,5,6,7]),([4,5],[6,7,2,3,4,1,5]))):
            v=sum((core.get_vec64(j) for j in prompt)).detach().cpu().numpy()
            h=HarmonicCode.from_fields(bank.layout,tuple(v[s] for s in bank.layout.slices[:3]))
            pre=bank.revision;pre_sha=bank.fingerprint();old={p.key:p for p in bank.pages};frames={};orig=port.Window.finish
            def watch(w,out):
                for f in out.zone_event_frames:
                    self.assertNotIn(f.tick_id,frames)
                    frames[f.tick_id]=f
                return orig(w,out)
            with patch.object(port.Window,'finish',watch):
                with core.native_knowledge_session(bank,h,mode='observe',budget=1) as session:
                    stats=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('diagnostic-fixture',prompt,answer,2.5)],wave_idx=i+1)
            self.assertGreater(stats.get('spiking_token_updates',0),0)
            self.assertEqual(session.learn_observed(f'fixture-page-{i}'),'acquired')
            page=next(p for p in bank.pages if p.key==f'fixture-page-{i}')
            a,e=next((a,e) for a,e in session.events if e.key==page.event)
            row,=tuple(r for w in session.windows for r in w['deliveries'] if (r['tick'],r['zone'])==(e.tick,e.zone))
            f=frames[e.tick];counts=(int((f.spikes_by_zone[e.zone]!=0).sum()),int((f.mesh_final_source==e.zone).sum()))
            self.assertEqual(counts,(e.spikes,e.mesh_tags))
            aa,bb=map(float,f.chemistry.zone_state[e.zone,:2]);energy=float(np.clip(aa*(1-bb),0,1))
            oldp=old.get(row['record']);old_id=None if oldp is None else (oldp.key,oldp.revision,oldp.fingerprint,oldp.event,oldp.code.fingerprint)
            lane=SelectedLane(e.tick,e.zone,row['record'],row['kind'],row['tile'],row['geometry'],row['base'],row['afferent'],row['dose'],old_id)
            if oldp is None:
                self.assertEqual(row['record'],'source')
                payload,_=bank.compose(h);candidate=tuple(l for l in port.lanes(bank.layout,payload,'source',1.) if (l.kind,l.index)==(row['kind'],row['tile']))
            else:candidate=tuple(l for l in port.lanes(bank.layout,oldp.payload,oldp.key,1.) if (l.kind,l.index)==(row['kind'],row['tile']))
            self.assertEqual(len(candidate),1);self.assertEqual(digest(candidate[0].values),row['geometry'])
            receipt=SelectedAcquisition(FIXTURE,authority,clock,core,bank,i,pre,pre_sha,'source' not in old,h.fingerprint,e,lane,
                tuple(port._hash_tensor(t) for t in (f.spikes_by_zone,f.mesh_activity,f.mesh_final_source)),counts,energy,
                page.key,page.revision,page.fingerprint,page.event,data_sha256((row,counts,energy,e.key,pre_sha)))
            receipts.append((receipt,page,e))
            self.assertEqual(e.source,h.fingerprint);self.assertEqual(e.read_record,'observed_source')
        cut=core.chemistry.tick
        def verify(r,p,e,callback):
            return verify_selected_acquisition(receipt=r,owner=core,bank=bank,page=p,event=e,authority=authority,clock=clock,
                current_epoch=2,current_tick=cut,authenticate_capture=callback,allow_fixture=True)
        for r,p,e in receipts:
            auth=lambda rr,pp,ep,t:rr is r and pp is p and ep==2 and t==cut
            if r.lane.record=='source':
                v=verify(r,p,e,auth);self.assertFalse(v.execution_permitted)
                status='actual-input-fallback-consistent-fixture'
            else:
                with self.assertRaisesRegex(ValueError,'existing Page'):verify(r,p,e,auth)
                status='old-page-actual-lane-refused'
            # Forge accepted source label or exact digest, tamper original capture.
            for bad in (replace(r,lane=replace(r.lane,record='source',old_page=None)),
                        replace(r,lane=replace(r.lane,tick=e.tick+1)),replace(r,counts=(e.spikes+1,e.mesh_tags)),
                        replace(r,frame_hashes=('0'*64,)*3),replace(r,epoch=99),replace(r,event=replace(e)),
                        replace(r,authority=object()),replace(r,clock=object()),replace(r,reserved_source_name_absent=False)):
                with self.assertRaises(ValueError):verify(bad,p,e,auth)
            outcomes.append(dict(page=p.key,event=e.key,actual_record=r.lane.record,old_page=r.lane.old_page,status=status,spikes=e.spikes,tags=e.mesh_tags))
        # N13/N14 adversarial selected-record reconstruction is synthetic,
        # not claimed as another actual acquisition. Keep actual new Event
        # and source stamp but supply OLD Page actual lane. Even a permissive
        # callback cannot override the structural source-lane mismatch.
        r,p,e=receipts[1];old=receipts[0][1]
        old_id=(old.key,old.revision,old.fingerprint,old.event,old.code.fingerprint)
        forged=replace(r,lane=replace(r.lane,record=old.key,old_page=old_id))
        with self.assertRaisesRegex(ValueError,'existing Page'):verify(forged,p,e,lambda *a:True)
        self.assertEqual(core.chemistry.tick,cut)
        print('GOA_SELECTED_ACQUISITION_ACTUAL',outcomes,'ticks',cut,'negative_controls',19)
