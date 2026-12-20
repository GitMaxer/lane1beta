import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from ziwago.app import tokenizer
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.scco.information_probe import calibrate,graph,buffered_actuation
from ziwago.scco.core import Config
from ziwago.scco.shadow_bridge import ShadowMesh,local_actuation_from_host

class InformationTests(unittest.TestCase):
    def data(self):
        x=np.zeros((20,3,8),dtype=np.uint8);x[::2,:,6]=1;x[::3,:,4]=1
        c=np.zeros((20,3,3));c[:,:,0]=.8;c[:,:,1]=.3
        return x,c
    def test_hash_merges_are_not_comments(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);v={'#':0,'a':1,'##':2,'####':3}
            (p/'vocab.json').write_text(json.dumps(v));(p/'merges.txt').write_text('#version: 0.2\n# #\n## ##\n')
            tokenizer._init_bpe_worker(str(p/'vocab.json'),str(p/'merges.txt'))
            vocab,m,c=tokenizer._worker_bpe_state();self.assertEqual(m,{('#','#'):0,('##','##'):1});self.assertEqual(tokenizer._bpe_encode_piece('#####',vocab,m,c),[3,0])
            enc=CompositionalVSABPEEncoder(str(p/'vocab.json'),str(p/'merges.txt'),n_base=2,n_sdr=32,n_modules=4,active_per_module=2,d_out=8)
            self.assertEqual(enc.bpe_children,{2:(0,0),3:(2,2)});self.assertEqual(enc.decompose_to_base_tokens(3),[0,0,0,0])
    def test_calibration_bounded_and_deterministic(self):
        x,c=self.data();a=calibrate(x,c,8);self.assertEqual(a,calibrate(x,c,8));self.assertTrue(all(1.35<=w<=3 for w in a.weights));self.assertEqual(len(set(a.selected)),8);self.assertEqual(a.selected[:3],(6,14,22))
    def test_no_training_mutation(self):
        x,c=self.data();xx=x.copy();cc=c.copy();calibrate(x,c,8);np.testing.assert_array_equal(x,xx);np.testing.assert_array_equal(c,cc)
    def test_invalid_training_rejected(self):
        x,c=self.data();x[0,0,0]=2
        with self.assertRaises(ValueError):calibrate(x,c,8)
        x,c=self.data();c[0,0,0]=np.nan
        with self.assertRaises(ValueError):calibrate(x,c,8)
        x,c=self.data()
        with self.assertRaises(ValueError):calibrate(x,c,8,cap=4)
    def test_zero_release_is_not_bypassed(self):
        x,c=self.data();a=calibrate(x,c,8);mesh=ShadowMesh(Config(zones=3,sources_per_zone=8,populations=8),graph(a,8,3,8),stream_ids=('org',))
        zero=np.zeros((3,3));sp=np.ones((3,1,8),dtype=np.uint8);act=local_actuation_from_host(SimpleNamespace(tick_id=0,zone_state=zero));f=mesh.step(sp,act,stream_ids=('org',));self.assertEqual(int(f.activity.sum()),0)
    def test_buffered_release_monotone_no_bypass(self):
        from ziwago.scco.chemistry import Actuation
        r=np.linspace(0,1,11);a=Actuation(3,r,np.ones(11),np.ones(11),np.ones(11),np.ones(11));b=buffered_actuation(a)
        self.assertEqual(b.tick,3);self.assertEqual(b.release[0],0);self.assertEqual(b.release[-1],1);self.assertTrue(np.all(np.diff(b.release)>=0));self.assertTrue(np.all(b.release>=r));self.assertTrue(np.all(b.release<=2*r));np.testing.assert_array_equal(a.release,r)
        with self.assertRaises(ValueError):buffered_actuation(a,alpha=1.1)
    def test_graph_budget(self):
        x,c=self.data();a=calibrate(x,c,8);d=graph(a,8,3,8);s=graph(a,8,3,8,selected=True);self.assertEqual(len(d),24);self.assertEqual(len(s),8);self.assertEqual({e.target for e in s},set(range(8)))
    def test_data_document_and_window_disjoint(self):
        d=json.loads((Path(__file__).resolve().parents[1]/'results/corpus_05.json').read_text());tr=d['rows']['train'];te=d['rows']['test'];self.assertEqual(len(tr),48);self.assertEqual(len(te),36)
        self.assertTrue({r['document_sha256'] for r in tr}.isdisjoint(r['document_sha256'] for r in te));self.assertTrue({tuple(r['ids']) for r in tr}.isdisjoint(tuple(r['ids']) for r in te))
        for rows,n in [(tr,8),(te,6)]:
            for k,tid in enumerate(d['target_ids']):self.assertEqual(sum(r['target']==k and r['ids'][-1]==tid for r in rows),n)
if __name__=='__main__':unittest.main()
