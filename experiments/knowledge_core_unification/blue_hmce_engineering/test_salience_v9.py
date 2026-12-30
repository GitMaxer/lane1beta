import os,dataclasses,unittest,copy
from pathlib import Path
import numpy as np
from crossed_panel import pilot_inventory
from salience_v9 import *
from salience_marker_v9 import MarkerSalienceV9,PooledMarkerSalienceV9,marker_groups
from salience_fixture_v9 import Fixture

class TestV9(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assets=os.environ.get('LANE1_GPT2_ASSETS','/tmp/lane1-ask-assets/data/gpt2')
        cls.fixture=Fixture(Path(__file__).resolve().parents[3],assets,3991,'informative')
        cls.src=pilot_inventory()[0];cls.w=cls.fixture.receipt(cls.src)
    def test_exact_bpe_and_baseline_refusal(self):
        w=self.w;self.assertEqual(b''.join(w.pieces),b' '+w.raw)
        w.validate()
        with self.assertRaises(ValueError):dataclasses.replace(w,base_analog_bytes=np.zeros(64,np.float32).tobytes()).validate()
        with self.assertRaises(ValueError):dataclasses.replace(w,retained=w.retained[::-1]).validate()
        ids=list(w.token_ids);i=next(i for i,p in enumerate(w.pieces)if p!=w.pieces[0]);ids[i]=ids[0]
        with self.assertRaises(ValueError):dataclasses.replace(w,token_ids=tuple(ids)).validate()
    def test_partial_ref_span_stock(self):
        w=self.w;g=groups(w)[0];ret=tuple(i for i in w.retained if i!=g.full_indices[-1]);bad=self.fixture.receipt(self.src,ret)
        p=SalienceV9(Config(enabled=True)).propose(bad,'fixed')
        self.assertIn('source_span_refused',p.status);self.assertEqual(p.weight_bytes,bad.weight_bytes);self.assertEqual(p.analog_bytes,bad.base_analog_bytes)
    def test_marker_missing_value_donor_refusal(self):
        w=self.w;g=next(g for g in marker_groups(w)if g.field=='mass_marker');ret=tuple(i for i in w.retained if i not in g.full_indices)
        bad=self.fixture.receipt(self.src,ret);p=MarkerSalienceV9(Config(enabled=True)).propose(bad,'fixed')
        self.assertIn('source_span_refused',p.status);self.assertEqual(p.analog_bytes,bad.base_analog_bytes)
    def test_category_fixed_positive_weight_matched_sham(self):
        w=self.w;m=SalienceV9(Config(enabled=True));p=m.propose(w,'fixed')
        self.assertEqual(p.status,'bounded_source_salience')
        self.assertAlmostEqual(float(p.weights.sum()),float(w.weights.sum()),places=9)
        self.assertAlmostEqual(float(p.weight_sham.sum()),float(w.weights.sum()),places=9)
        self.assertAlmostEqual(float(np.abs(p.weights-w.weights).sum()),float(np.abs(p.weight_sham-w.weights).sum()),places=9)
        self.assertAlmostEqual(float(np.linalg.norm(p.analog)),1.,places=6);self.assertAlmostEqual(float(np.linalg.norm(p.weight_sham_analog)),1.,places=6)
        self.assertAlmostEqual(p.candidate_angle,p.angle_sham_angle,places=6)
        gs=groups(w);ix={i for g in gs for i in g.local_indices}
        for i in range(len(w.weights)):
            if i not in ix:self.assertEqual(p.weights[i],w.weights[i]);self.assertEqual(p.weight_sham[i],w.weights[i])
        for j in (0,1):
            ix=[i for g in gs if g.participant==j for i in g.local_indices]
            self.assertAlmostEqual(float(p.weights[ix].sum()),float(w.weights[ix].sum()),places=9)
        with self.assertRaises(ValueError):p.weights[0]=42
    def test_field_local_preserves_b_weights(self):
        w=self.w;m=MarkerSalienceV9(Config(enabled=True));p=m.propose(w,'fixed');self.assertEqual(p.status,'bounded_source_salience')
        gs=marker_groups(w)
        for g in groups(w):
            if g.field in ('kind','texture'):
                np.testing.assert_array_equal(p.weights[list(g.local_indices)],w.weights[list(g.local_indices)])
                np.testing.assert_array_equal(p.weight_sham[list(g.local_indices)],w.weights[list(g.local_indices)])
        for j in (0,1):
            for a,b in m._pools(w.weights,gs,j):
                ix=np.r_[a,b];self.assertAlmostEqual(float(p.weights[ix].sum()),float(w.weights[ix].sum()),places=9)
                self.assertAlmostEqual(float(p.weight_sham[ix].sum()),float(w.weights[ix].sum()),places=9)
    def test_pooled_marker_same_participant_and_other_untouched(self):
        w=self.w;m=PooledMarkerSalienceV9(Config(enabled=True));p=m.propose(w,'fixed');self.assertEqual(p.status,'bounded_source_salience')
        gs=marker_groups(w);changed={i for g in gs for i in g.local_indices}
        for j in range(len(w.weights)):
            if j not in changed:self.assertEqual(p.weights[j],w.weights[j]);self.assertEqual(p.weight_sham[j],w.weights[j])
        for j in (0,1):
            ix=[i for g in gs if g.participant==j for i in g.local_indices]
            self.assertAlmostEqual(float(p.weights[ix].sum()),float(w.weights[ix].sum()),places=9)
        self.assertEqual(p.policy,'PooledMarkerSalienceV9')
    def test_degenerate_vectors_exact_stock(self):
        w=self.w;v=np.ones_like(w.vectors)*.125;q,_=analog(v,w.weights)
        bad=TokenInput.from_arrays(w.source_id,w.revision,w.raw,w.split,w.evidence,w.provider_sha,w.owner_sha,w.token_ids,w.pieces,w.retained,v,w.weights,q)
        p=SalienceV9(Config(enabled=True)).propose(bad,'fixed')
        self.assertIn('degenerate',p.status);self.assertEqual(p.analog_bytes,bad.base_analog_bytes)
    def test_independent_source_and_provider_gate(self):
        m=SalienceV9(Config(enabled=True));w=self.w;m.observe(w)
        with self.assertRaises(ValueError):m.observe(w)
        other=next(s for s in pilot_inventory()if s.source_id!=self.src.source_id and s.group==self.src.group)
        a=self.fixture.receipt(other)
        with self.assertRaises(ValueError):m.observe(dataclasses.replace(a,split='cal'))
        with self.assertRaises(ValueError):m.observe(dataclasses.replace(a,provider_sha='a'*64))
        self.assertEqual(m.propose(w,'adaptive').status,'unqualified_adaptive')
    def test_null_calibration_abstains_exact(self):
        f=Fixture(Path(__file__).resolve().parents[3],os.environ.get('LANE1_GPT2_ASSETS','/tmp/lane1-ask-assets/data/gpt2'),4021,'aliased_short')
        rows=[f.receipt(s)for s in pilot_inventory()]
        m=PooledMarkerSalienceV9(Config(enabled=True,seed=4021))
        for w in rows:
            if w.split in ('fit','cal'):m.observe(w)
        self.assertFalse(m.fit()['report']['qualified'])
        for w in rows[::10]:
            p=m.propose(w);self.assertEqual(p.status,'unqualified_adaptive');self.assertEqual(p.analog_bytes,w.base_analog_bytes)
        snap=m.snapshot();self.assertTrue(m.verify_snapshot(snap))
        bad=copy.deepcopy(snap);bad['summary']['model']=[.2,.5];self.assertFalse(m.verify_snapshot(bad))
    def test_repeated_id_vector_integrity(self):
        w=self.w;ids=[w.token_ids[i]for i in w.retained]
        j=next(j for j,i in enumerate(ids)if i in ids[:j]);v=w.vectors.copy();v[j,0]+=.01;q,_=analog(v,w.weights)
        with self.assertRaises(ValueError):TokenInput.from_arrays(w.source_id,w.revision,w.raw,w.split,w.evidence,w.provider_sha,w.owner_sha,w.token_ids,w.pieces,w.retained,v,w.weights,q)
if __name__=='__main__':unittest.main()
