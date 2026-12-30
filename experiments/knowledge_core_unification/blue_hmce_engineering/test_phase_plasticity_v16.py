"""Actual pinned SLL method fixtures, not a Flat organism."""
import dataclasses,threading,unittest,copy
from test_acquisition_v12 import _FakeMoE,_out
from test_native_read_v11 import Fixture,REPO,ASSETS
from phase_plasticity_v16 import *
from compact_v7 import compact_inventory
from ziwago.organism.trainer_handoff import data_sha256

def loop():
    z=SpikingLanguageLoop(_FakeMoE(),seed=13,learning_rate=.2);z.ensure_tokens([101,102,103,104,105,106,50256]);return z

def out(position,slot,eventless=False):
    o=_out();o.language_onset=position==0
    for i,f in enumerate(o.zone_event_frames):
        f.tick_id=40+3*slot+i;f.active_zone_ids=(0,)
        if eventless:f.mesh_winner_zones.fill_(-1);f.mesh_final_source=torch.full((1,32),-2,dtype=torch.long)
    return o

class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f=Fixture(REPO,ASSETS/'data/gpt2');ss=[s for s in compact_inventory('badge')if s.split in ('fit','cal')][:2];cls.src={}
        for i,s in enumerate(ss):
            ids,pieces=f.tokenize(s.raw);cls.src[str(i)]=SourceSeal(s.source_id,s.revision,s.raw,s.split,ids,pieces)
    def run_scope(self,mode,ref=None,eventless=None,continuation=False):
        l=loop();receipts=[];i=0
        with FixtureScope(l,mode,self.src,reference=ref,fixture=True)as s:
            for k,src in self.src.items():
                s.prepared(k,src);prefix=()
                for j,t in enumerate((101+int(k),EOS)if not continuation else (101+int(k),104,EOS)):
                    o=out(j,i,(i in eventless if type(eventless)is set else eventless==i));l.predict(o,l.token_ids);r=s.learn(o,t,prefix,k);receipts.append(r);i+=1
                    if t!=EOS:prefix+=t,
            self.assertNotIn('_predict_token',vars(l))
        self.assertNotIn('_learn_token',vars(l));return l,s,receipts
    def test_exact_original_stock_passive(self):
        a,sc,r=self.run_scope('stock');b=loop();i=0;direct=[]
        for k in self.src:
            for j,t in enumerate((101+int(k),EOS)):
                o=out(j,i);b.predict(o,b.token_ids);direct.append(b.learn(o,t,b.token_ids));i+=1
        self.assertEqual(r,direct);self.assertEqual(data_sha256(a.export_state_dict()),data_sha256(b.export_state_dict()));self.assertEqual(len(sc.records),4);self.assertTrue(all(x.eventful for x in sc.records))
    def test_matched_actual_per_phase_path_and_local_sham(self):
        a,stock,_=self.run_scope('stock');ref=DoseReference.from_scope(stock);arms={}
        for arm in ('dose','phase','sham'):
            l,s,_=self.run_scope(arm,ref);z=s.summary()['ledger'];self.assertTrue(z['qualified'],z);self.assertEqual(z['positions'],4);self.assertEqual(z['physical_ticks'],{'ONSET':6,'STOP':6});arms[arm]=s
            self.assertTrue(all(x['certificate']['expected_after']==x['w_after']for x in s.receipts));self.assertTrue(all(x['error_sha']==x['writer']['stock_error_sha']for x in s.receipts))
        x,y=arms['phase'].receipts[0],arms['sham'].receipts[0];self.assertEqual(x['teacher_read_sha'],y['teacher_read_sha']);self.assertEqual(x['score_sha'],y['score_sha']);self.assertNotEqual(x['writer']['write_error_sha'],y['writer']['write_error_sha']);self.assertAlmostEqual(x['writer']['sham']['actual_cosine'],y['writer']['sham']['sham_cosine'],places=6)
        for s in arms.values():
            for x in s.receipts:
                if x['phase']=='STOP':self.assertEqual(x['error_sha'],x['writer']['write_error_sha'])
        for p in ('ONSET','STOP'):
            vals=[x.summary()['ledger']['actual'][p]for x in arms.values()];self.assertLess(max(vals)-min(vals),2e-6)
    def test_eventless_no_write_and_no_hidden_fill(self):
        _,stock,_=self.run_scope('stock');ref=DoseReference.from_scope(stock);l,s,_=self.run_scope('phase',ref,eventless=0)
        x=s.receipts[0];self.assertFalse(x['eventful']);self.assertEqual(x['actual'],0);self.assertEqual(x['w_before'],x['w_after']);self.assertIsNone(x['certificate']);self.assertIsNone(x['writer']);self.assertEqual(s.summary()['ledger']['eventful']['ONSET'],1)
        _,z,_=self.run_scope('phase',ref,eventless={0,2});self.assertFalse(z.summary()['ledger']['qualified']);self.assertEqual(z.summary()['ledger']['actual']['ONSET'],0);self.assertEqual(z.summary()['ledger']['underfill']['ONSET'],ref.targets['ONSET'])
    def test_continuation_separate_and_exact_phase(self):
        _,stock,_=self.run_scope('stock',continuation=True);ref=DoseReference.from_scope(stock);l,s,_=self.run_scope('phase',ref,continuation=True)
        self.assertIn('CONTINUE',ref.targets);self.assertTrue(s.summary()['ledger']['qualified']);self.assertEqual(s.summary()['phase_counts'],{'ONSET':2,'CONTINUE':2,'STOP':2})
        for r in s.receipts:
            if r['phase']=='CONTINUE':self.assertEqual(r['writer']['stock_error_sha'],r['writer']['write_error_sha'])
    def test_phase_refusal_owner_and_direct_writer(self):
        a=loop();_,stock,_=self.run_scope('stock');ref=DoseReference.from_scope(stock)
        with self.assertRaises((ValueError,RuntimeError)):FixtureScope(a,'phase',self.src,reference=ref)
        s=FixtureScope(a,'phase',self.src,reference=ref,fixture=True)
        with s:
            src=self.src['0'];s.prepared('0',src);o=out(0,0);a.predict(o,a.token_ids)
            with self.assertRaises((ValueError,RuntimeError)):s.learn(o,EOS,(),'0')
            with self.assertRaises((ValueError,RuntimeError)):s.learn(o,101,(104,),'0')
            with self.assertRaises((ValueError,RuntimeError)):s._writer(a.w_projector,torch.zeros(a.d_features),torch.zeros(len(a.token_ids)),.2)
            fails=[]
            def foreign():
                try:s.learn(o,101,(),'0')
                except (ValueError,RuntimeError):fails.append(True)
            t=threading.Thread(target=foreign);t.start();t.join();self.assertEqual(fails,[True])
            s.learn(o,101,(),'0')
            with self.assertRaises((ValueError,RuntimeError)):s.learn(o,101,(),'0')
            z=out(1,1);a.predict(z,a.token_ids);s.learn(z,EOS,(101,),'0')
        with self.assertRaises((ValueError,RuntimeError)):s.learn(z,EOS,(101,),'0')
    def test_reference_chronology_and_tamper_refusal(self):
        _,s,_=self.run_scope('stock');r=list(s.records)
        with self.assertRaises((ValueError,RuntimeError)):DoseReference(r[::-1])
        with self.assertRaises((ValueError,RuntimeError)):DoseReference([dataclasses.replace(r[0],mode='phase'),*r[1:]])
        with self.assertRaises((ValueError,RuntimeError)):DoseReference([r[0],dataclasses.replace(r[1],w_before='0'*64),*r[2:]])
        ref=DoseReference.from_scope(s);d=DoseLedger(ref)
        with self.assertRaises((ValueError,RuntimeError)):d.offer(r[1].slot)
        with self.assertRaises((ValueError,RuntimeError)):d.settle(dataclasses.replace(r[0],mode='phase',actual=1e6))
        self.assertFalse(d.summary()['qualified'])
        # Public record construction cannot qualify an arbitrary calibration;
        # corrupt actual scope receipt also refuses re-qualification.
        s._receipts[0]['actual']+=.01
        with self.assertRaises((ValueError,RuntimeError)):DoseReference.from_scope(s)
    def test_source_seal_held_and_bpe_tamper_refused(self):
        x=self.src['0']
        with self.assertRaises((ValueError,RuntimeError)):dataclasses.replace(x,split='heldout')
        with self.assertRaises((ValueError,RuntimeError)):dataclasses.replace(x,raw=x.raw+b' ')
        l=loop();s=FixtureScope(l,'stock',self.src,fixture=True)
        with s:
            with self.assertRaises((ValueError,RuntimeError)):s.prepared('0',dataclasses.replace(x,revision=1))

if __name__=='__main__':unittest.main()
