import json,lzma,unittest
from rerank import admit_returned
from pathlib import Path
def read(n):
    p=Path(__file__).with_name(n+'.json')
    return json.loads(p.read_bytes() if p.exists() else lzma.decompress(p.with_suffix('.json.xz').read_bytes()))
def top(row,arm):
    ids=row[arm]['ids'];return bool(ids) and ids[0]==row['target']
class Receipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first=read('receipt');cls.anchor=read('anchor_receipt');cls.trained=read('trained_receipt');cls.scale=read('scale_receipt');cls.rerank=read('rerank_receipt')
    def test_physical_matrix(self):
        a=self.first;self.assertEqual(len(a['rows']),128);self.assertEqual(a['physical_ticks'],256);self.assertEqual(a['sll_updates'],0)
        for seed in (71,72):
            for i in range(8):
                r=[x for x in a['rows'] if x['seed']==seed and x['source']==i]
                self.assertEqual(len(r),8);self.assertEqual(len(set(x['source_sha'] for x in r)),1)
                self.assertTrue(all(x['ticks'][0]['chemistry']['raw']==r[0]['ticks'][0]['chemistry']['raw'] for x in r))
    def test_iso_vigilance(self):
        r=[x for x in self.first['comparisons'] if x['pair']=='iso_ach_ne'];self.assertEqual(len(r),32)
        for x in r:
            self.assertTrue(all(x['equal'][k] for k in ('source','trn','fo_gate','relay','ec','dg','ca3','context')))
            self.assertFalse(x['equal']['ec_gated']);self.assertEqual(x['code_hd'],[0]*4)
            self.assertEqual(x['steps'],[8,6])
    def test_vigilance_and_da(self):
        for x in self.first['comparisons']:
            if x['pair']=='vigilance':
                self.assertTrue(x['equal']['source']);self.assertFalse(x['equal']['relay']);self.assertGreater(x['code_hd'][0],0)
            elif x['pair']=='da':
                self.assertTrue(all(x['equal'].values()));self.assertEqual(x['code_hd'],[0]*4)
    def test_low_recall(self):
        rr=[x for x in self.first['retrieval'] if x['arm']=='vigilance_low']
        self.assertEqual(len(rr),32)
        self.assertEqual(sum(bool(x['adaptive_ids']) and x['adaptive_ids'][0]==x['target'] for x in rr),11)
        self.assertTrue(all(x['ec_unique_top'] for x in rr))
    def test_small_anchor(self):
        a=self.anchor;self.assertEqual(a['physical_ticks'],64)
        rr=[x for x in a['rows'] if x['known']];self.assertEqual(len(rr),256)
        self.assertEqual(sum(top(x,'raw') for x in rr),229)
        self.assertTrue(all(top(x,'anchor') and x['source_gate'] for x in rr))
        unknown=[x for x in a['rows'] if not x['known']]
        self.assertEqual(len(unknown),64);self.assertTrue(all(not x['source_gate'] for x in unknown))
    def test_trained_local(self):
        self.assertEqual(self.trained['physical_ticks'],0);self.assertEqual(self.trained['native_local_ca3_writes'],64)
        rr=[x for r in self.trained['rows'] for x in r['pairs']]
        self.assertEqual(sum(x['ca3_hd']>0 for x in rr),9)
        self.assertEqual(sum(x['code_hd'][2]>0 for x in rr),4)
        self.assertTrue(all(x['code_hd'][0]==0 and x['arms']['low']['correct'] and x['arms']['high']['correct'] for x in rr))
    def test_scale_matrix(self):
        a=self.scale;self.assertEqual(a['physical_ticks'],320);self.assertEqual(a['sll_updates'],0)
        self.assertEqual(len(a['known']),32);self.assertEqual(len(set(a['known'])),32)
        known=[x for x in a['rows'] if x['known']];unknown=[x for x in a['rows'] if not x['known']]
        self.assertEqual(len(known),256);self.assertEqual(len(unknown),64)
        # Exact source provenance gate may abstain but never certify another
        # exact source. No semantic claim for unobserved inputs.
        for x in a['rows']:
            for arm in ('raw_anchor','span_anchor'):
                if x[arm]['source_gate']:self.assertTrue(x['known'] and top(x,arm))
    def test_scale_read_and_gate(self):
        rr=[x for x in self.scale['rows'] if x['known'] and x['arm']=='vigilance_low']
        self.assertEqual(len(rr),128)
        self.assertEqual(sum(top(x,'stock') for x in rr),32)
        for k in ('raw_anchor','span_anchor'):
            self.assertEqual(sum(top(x,k) for x in rr),124)
            self.assertTrue(all(x['target'] in x[k]['ids'] for x in rr))
    def test_rerank_and_same_source_ambiguity(self):
        self.assertTrue(all(x['correct'] if x['known'] else x['selected'] is None for x in self.rerank['rows']))
        self.assertEqual(len(self.rerank['duplicate_owner']),2)
        self.assertTrue(all(x['selected'] is None and len(x['returned'])==2 for x in self.rerank['duplicate_owner']))
    def test_admit_returned_never_invents_candidate(self):
        self.assertEqual(admit_returned([2,4],[4],(1,),{4:(1,)}),4)
        self.assertIsNone(admit_returned([2],[4],(1,),{4:(1,)}))
        self.assertIsNone(admit_returned([2,4],[2,4],(1,),{2:(1,),4:(1,)}))
        self.assertIsNone(admit_returned([4],[4],(2,),{4:(1,)}))
if __name__=='__main__':unittest.main()
