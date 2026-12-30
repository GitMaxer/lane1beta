"""Independent audit mutation controls using actual closed prefix; no owner."""
import copy,os,unittest
from pathlib import Path
from audit_v11_actual import *
RAW=Path(os.environ.get('V11_RAW',str(HERE.parents[2].parent/'lane1-hmce-v11/results/3581-retry.jsonl')));VOCAB=Path('/tmp/lane1-ask-assets/data/gpt2/vocab.json')
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows,_=prefix_read(RAW);cls.s=rows[0];cls.bpe=ASCII_BPE(VOCAB);cls.cases=source_inventory(cls.s,cls.bpe);cls.stock=next(r for r in rows if r.get('arm')=='stock_bare');cls.mon=next(r for r in rows if r.get('arm')=='wrapped_default'and r['key']==cls.stock['key'])
    def test_raw_and_only_instrumentation_metadata_diagnostic(self):
        a=self.stock;b=copy.deepcopy(a);next(e for e in b['events']if e['stage']=='stimulus_vector')['caller']=['fixture_outer_wrapper',17];z=comparison(a,b);self.assertFalse(z['raw_strict_success']);self.assertTrue(z['caller_only_exact']);self.assertEqual(len(z['caller_only_differences']),1)
        next(e for e in b['events']if e['stage']=='physical')['active']=[];z=comparison(a,b);self.assertFalse(z['raw_strict_success']);self.assertFalse(z['caller_only_exact'])
    def test_actual_complete_score_and_tamper(self):
        c=self.cases[self.stock['key']];z=physical(self.stock,c,self.bpe,self.s);self.assertGreater(z['full_scores'],0)
        b=copy.deepcopy(self.stock);b['ranks'][0]['score_f32_b64']='AAAA';b['parity_sha']=raw_signature(b)
        with self.assertRaises((ValueError,RuntimeError)):physical(b,c,self.bpe,self.s)
    def test_independent_protected_plan_and_delivery_tamper(self):
        c=self.cases[self.mon['key']];z=physical(self.mon,c,self.bpe,self.s);a=extract_filter(self.mon,c,z,self.s,self.bpe);self.assertTrue(a['qualified']);x=next(iter(a['plans'].values()));p=g8_expected(c,self.bpe,x['stock_ids'],'preserve');q=g8_expected(c,self.bpe,x['stock_ids'],'sham');self.assertEqual(len(p['actual_ids']),len(q['actual_ids']));self.assertFalse(set(q['added_sites'])&set(p['protected_sites']))
        b=copy.deepcopy(self.mon);r=next(e for e in b['geometry']if e['stage']=='v11_filter_plan');r['actual_sites'].append(r['actual_sites'][-1]);r['actual_ids'].append(r['actual_ids'][-1])
        with self.assertRaises((ValueError,RuntimeError)):extract_filter(b,c,z,self.s,self.bpe)
if __name__=='__main__':unittest.main()
