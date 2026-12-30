"""Actual pinned native methods on isolated fixtures only, no Flat owner."""
import sys,unittest,dataclasses
from pathlib import Path
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
sys.path[:0]=[str(BASE/'blue_hmce_address_provenance'),str(BASE/'blue_hmce_pole_provenance'),str(BASE/'blue_hmce_relation_gate'),str(BASE/'blue_hmce_native'),str(BASE/'next_native')]
import torch
from test_native_read_v11 import Mini,Fixture,REPO,ASSETS
from test_acquisition_v12 import _FakeMoE,_out
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from native_source_scope_v17a import *
from native_phase_adapter_v17a import load_donor, observed_scope_class,BudgetBridge,Slot,Reference
from g12_source_panel import inventory,category,key
from run_native_factorial_v17a import StockCalibrationObserver,actual_slot_map,source_rows,verify_activation,build_panel
DONOR=REPO.parent/'lane1-ask-wave5-prep/phase'
class SourceMini(Mini):
    _language_apical_context=Flat._language_apical_context
    _language_apical_cue=Flat._language_apical_cue
    _language_apical_cache_key=staticmethod(Flat._language_apical_cache_key)
    _language_apical_memory_stamp=staticmethod(Flat._language_apical_memory_stamp)
    def __init__(self,f):
        super().__init__(f);self.dendritic_plateau_readout=DendriticPlateauMatrixReadout(d_vec=64,d_dend=64,max_pos=8,seed=19);self.apical_feedback_enabled=True;self._apical_episode_cache=None
class IntegratedMini(SourceMini):
    def __init__(self,f):
        super().__init__(f);self.spiking_language_loop=SpikingLanguageLoop(_FakeMoE(),seed=13,learning_rate=.2);self.spiking_language_loop.ensure_tokens([101,102,103,104,105,106,50256])
    def _language_token_components(self,q,prefix,pos,*a,**kw):
        o=_out();o.language_onset=pos==0
        for i,f in enumerate(o.zone_event_frames):f.tick_id=self.chemistry.tick+i+1;f.active_zone_ids=(0,)
        self.chemistry.tick+=len(o.zone_event_frames);return self.spiking_language_loop.predict(o,self.spiking_language_loop.token_ids),o

class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f=Fixture(REPO,ASSETS/'data/gpt2');cls.ss=inventory('A')+inventory('B');cls.s=cls.ss[0];cls.unknown=next(s for s in cls.ss if category(s)=='unknown_ref');cls.novel=next(s for s in cls.ss if category(s)=='new_partner')
        cls.donor=load_donor(DONOR);cls.Observed=observed_scope_class(cls.donor)
    def test_exact_native_source_prepare_empty_and_writer_delivery(self):
        c=SourceMini(self.f);logs=[];g=Gate(c,self.ss,'keyed',logs.append,key_fn=key,parse_fn=parse);w={self.s.source_id:expanded_witness(c,self.s)};src=self.s
        with g.scope([src.source_id]),NativeSourceScope(c,g,[src],w,'source_cue',logs.append,training=True,wave=1,experimental_token=EXPERIMENT_TOKEN).scope()as scope:
            raw=c.compute_stimulus_vec64(list(w[src.source_id].bpe.token_ids));r=c._prepare_language_query(src.prompt,raw);p=scope.receipts[f'wave1-0-{src.source_id}'];self.assertIsNone(p['selected_row']);self.assertGreaterEqual(p['actual_cleanup_attempts'],1)
            ids=p['primary']['stock'];q=torch.nn.functional.normalize(r[0],dim=0);row=ReadoutBanks._imprint_ca3_pole(c.dendritic_plateau_readout,q,list(ids),[1001],1.);c.dendritic_plateau_readout.register_episode_trace(row,[1001,50256]);self.assertEqual(row,0);self.assertEqual(len(scope.native_writer_receipts),1)
            self.assertTrue(len(scope.native_writer_receipts[0]['actual_native_writer_delivered'])>len(ids));self.assertTrue(torch.equal(q,c.dendritic_plateau_readout.w_ca3_attractors[row]))
        self.assertNotIn('_prepare_language_query',vars(c));self.assertEqual(g.rows,[{key(src)}])
    def test_known_composition_rowless_is_separate_and_unknown_refuses(self):
        c=SourceMini(self.f);g=Gate(c,self.ss,'keyed',lambda x:None,key_fn=key,parse_fn=parse);src=self.novel;w={s.source_id:expanded_witness(c,s)for s in (src,self.unknown)}
        for s,allowed,ok in ((src,False,False),(self.unknown,True,False),(src,True,True)):
            with g.scope():
                if not ok:
                    with self.assertRaises((ValueError,RuntimeError)):
                        with NativeSourceScope(c,g,[s],w,'source_cue',lambda _:None,training=False,wave=2,allow_known_rowless_read=allowed,experimental_token=EXPERIMENT_TOKEN).scope():c._prepare_language_query(s.prompt,c.compute_stimulus_vec64(list(w[s.source_id].bpe.token_ids)))
                else:
                    with NativeSourceScope(c,g,[s],w,'source_cue',lambda _:None,training=False,wave=2,allow_known_rowless_read=allowed,experimental_token=EXPERIMENT_TOKEN).scope()as n:
                        c._prepare_language_query(s.prompt,c.compute_stimulus_vec64(list(w[s.source_id].bpe.token_ids)));z=next(iter(n.receipts.values()));self.assertIsNone(z['selected_row']);self.assertTrue(z['rowless_known_geometry']);self.assertFalse(z['foreign_fallback'])
    def make_loop(self):
        l=SpikingLanguageLoop(_FakeMoE(),seed=13,learning_rate=.2);l.ensure_tokens([101,102,103,104,105,106,50256]);o=_out();o.language_onset=True
        for f in o.zone_event_frames:f.active_zone_ids=(0,)
        return l,o
    def observed(self,l,o,mode='stock',budget=None,guard=None):
        source_sha=sha(b'fixture source');slot=Slot(0,source_sha,'fixture-L',0,'ONSET',sha(canon(((),102))));logs=[]
        def source(lesson,pos,out):return dict(source_sha=source_sha,cue_sha=sha(b'fixture cue'),physical_sha=sha(b'fixture phys'),prefix=[],ticks=[f.tick_id for f in out.zone_event_frames],eventful=bool(l.last_spike_nonzero))
        if guard is None:Q=torch.eye(l.d_features,dtype=torch.float64)[:,:1].clone();kw={}
        else:Q,X,targets,floor=guard;kw=dict(X=X,targets=targets,floor=floor)
        with self.Observed(l,Q,mode,logs.append,source,lambda k,i:slot,budget=budget,**kw)as s:
            l.predict(o,l.token_ids)
            with s.teacher(o,102,0,'fixture-L',1.):z=l.learn(o,102,l.token_ids);s.result(z)
        return z,s.actual_records[0],slot
    def test_actual_donor_stock_observer_exact_native_result(self):
        a,o=self.make_loop();a.predict(o,a.token_ids);r=a.learn(o,102,a.token_ids);b,p=self.make_loop();z,receipt0,slot=self.observed(b,p)
        self.assertEqual(r,z);self.assertEqual(data_sha256(a.export_state_dict()),data_sha256(b.export_state_dict()));self.assertEqual(receipt0['W_after'],receipt0['rounded_certificate']['expected_after']);self.assertEqual(receipt0['ordinary_error']['raw_sha'],receipt0['actual_writer_error']['raw_sha'])
    def test_v18_native_donor_phase_actual_raw_certificate(self):
        a,o=self.make_loop();_,stock,slot=self.observed(a,o);ref=[Reference(slot,float(stock['actual_applied']),True,stock['receipt_sha'])]
        for mode in ('phase_capped','sham_capped'):
            b,p=self.make_loop();b.predict(p,b.token_ids);X=b.decoder_input(b.last_features).detach()[None,:];Q=(X[0].double()/X[0].double().norm())[:,None];scores=(X@b.w_projector).double();targets=scores.argmax(1);floor=.5*(scores[0,targets[0]]-scores);from ziwago.cortex.spiking_language import _PREDICTIONS
            # consume fixture prediction by native ordinary fresh scope? Use a
            # separate byte-identical fresh loop/out to keep observer preflight quiescent.
            b,o2=self.make_loop();budget=BudgetBridge(ref);_,z,_=self.observed(b,o2,mode,budget,(Q,X,targets,floor));self.assertEqual(z['rounded_certificate']['expected_after'],z['W_after']);self.assertLessEqual(z['actual_applied'],budget.ledger.reference[0].stock_actual*.65);self.assertEqual(z['v18_match']['certificate']['error_sha'],z['actual_writer_error']['raw_sha']);self.assertEqual(z['v18_match']['certificate']['write_read_sha'],z['actual_writer_read']['raw_sha'])
    def test_integrated_actual_source_prepare_to_native_stock_teacher_writer_receipt(self):
        c=IntegratedMini(self.f);g=Gate(c,self.ss,'keyed',lambda _:None,key_fn=key,parse_fn=parse);src=self.s;w={src.source_id:expanded_witness(c,src)};logs=[];lesson=f'wave1-0-{src.source_id}';slot=Slot(0,src.digest,lesson,0,'ONSET',sha(canon(((),102))))
        with g.scope([src.source_id]),NativeSourceScope(c,g,[src],w,'source_cue',logs.append,training=True,wave=1,experimental_token=EXPERIMENT_TOKEN).scope()as source:
            raw=c.compute_stimulus_vec64(list(w[src.source_id].bpe.token_ids));p=c._prepare_language_query(src.prompt,raw);Q=torch.eye(c.spiking_language_loop.d_features,dtype=torch.float64)[:,:1].clone()
            with self.Observed(c.spiking_language_loop,Q,'stock',logs.append,source.current_teacher,lambda k,i:slot)as phase:
                _,out=c._language_token_components(p[0],[],0)
                with phase.teacher(out,102,0,lesson,1.):z=c.spiking_language_loop.learn(out,102,c.spiking_language_loop.token_ids);phase.result(z)
            r=phase.actual_records[0];self.assertEqual(r['source_cue_receipt'],source.receipts[lesson]['cue_sha']);self.assertEqual(r['source_sha'],src.digest);self.assertEqual(r['W_after'],r['rounded_certificate']['expected_after']);self.assertEqual(r['ordinary_error']['raw_sha'],r['actual_writer_error']['raw_sha'])
            ids=source.receipts[lesson]['primary']['stock'];q=torch.nn.functional.normalize(p[0],dim=0);row=ReadoutBanks._imprint_ca3_pole(c.dendritic_plateau_readout,q,list(ids),[1001],1.);c.dendritic_plateau_readout.register_episode_trace(row,[1001,50256]);self.assertEqual(source.native_writer_receipts[0]['cue_sha'],r['source_cue_receipt'])
    def test_stock_calibration_actual_passive_source_and_exact_slot_map(self):
        c=IntegratedMini(self.f);p=build_panel(self.f.tokenize);legacy,rows,instances=source_rows(p);slots=actual_slot_map(p,rows,3);self.assertEqual(len(slots),192);self.assertEqual([x.index for x in slots.values()],list(range(192)))
        src=p.Btrain[0];r=rows[src];obs=StockCalibrationObserver(c,[r],4,lambda _:None)
        with obs.scope():
            raw=c.compute_stimulus_vec64(list(r['prompt_ids']));prepared=c._prepare_language_query(r['prompt'],raw);_,out=c._language_token_components(prepared[0],[],0);lesson=f'wave4-0-{r["key"]}';z=obs.source_receipt(lesson,0,out);self.assertEqual(z['source_instance_sha'],src);self.assertEqual(z['source_sha'],r['raw_sha'])
        with self.assertRaises((ValueError,RuntimeError)):verify_activation()
    def test_scope_closed_without_internal_token(self):
        c=SourceMini(self.f);g=Gate(c,self.ss,'keyed',lambda x:None,key_fn=key,parse_fn=parse)
        with self.assertRaises((ValueError,RuntimeError)):NativeSourceScope(c,g,[],{},'source_cue',lambda x:None,training=False,wave=0)
if __name__=='__main__':unittest.main()
