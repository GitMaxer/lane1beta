import json, math, unittest
from pathlib import Path
from admission import decide

class AdmissionTest(unittest.TestCase):
    def test_exact_repeat(self):
        self.assertEqual(decide((1,2),[(1,2)],[1.0]).action,'repeat')
    def test_order_different(self):
        self.assertEqual(decide((2,1),[(1,2)],[1.0]).action,'defer_collision')
    def test_boundary(self):
        self.assertEqual(decide((3,),[(1,)], [.985]).action,'defer_collision')
        self.assertEqual(decide((3,),[(1,)], [.984999]).pole,1)
    def test_capacity(self):
        self.assertEqual(decide((3,),[(1,)], [0.0],capacity=1).action,'defer_capacity')
        self.assertEqual(decide((1,),[(1,)], [1.0],capacity=1).action,'repeat')
    def test_drift(self):
        self.assertEqual(decide((1,),[(1,),(2,)],[.98,.99]).action,'defer_drift')
        self.assertEqual(decide((2,),[(1,),(2,)],[1.,1.]).action,'defer_drift')
    def test_validation(self):
        for source,owners,s in [((),[],[]),((1,),[],[0.]),((True,),[],[]),((1,),[(2,)],[math.nan]),((1,),[(2,),(2,)],[1.,1.])]:
            with self.subTest(source=source,owners=owners,s=s):
                with self.assertRaises(ValueError):decide(source,owners,s)
class ReceiptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import gzip
        f=Path(__file__).with_name('receipt.json')
        cls.data=json.loads(f.read_text()) if f.exists() else json.loads(gzip.decompress(f.with_suffix('.json.gz').read_bytes()))
    def test_trial_matrix(self):
        r=self.data['rows']
        self.assertEqual(len(r),120)
        self.assertEqual(len({(x['seed'],x['family'],x['kind'],x['reverse']) for x in r}),120)
        self.assertEqual(self.data['physical_ticks'],0)
    def test_no_deferred_mutation(self):
        r=[x['guard']['records'][1] for x in self.data['rows'] if x['guard']['second_deferred']]
        self.assertEqual(len(r),24)
        self.assertTrue(all(x['before']==x['after'] and x['written'] is None for x in r))
    def test_disparate_outcomes(self):
        r=[x for x in self.data['rows'] if x['kind']=='contrast']
        self.assertEqual(sum(x['stock']['same_pole'] for x in r),48)
        self.assertEqual(sum(x['raw']['same_pole'] for x in r),24)
        self.assertEqual(sum(x['guard']['same_pole'] for x in r),0)
        self.assertEqual(sum(x['guard']['old_trace_intact'] for x in r),48)
        self.assertTrue(all(x['raw']['records'][0]['ids']!=x['raw']['records'][1]['ids'] for x in r))
    def test_paraphrase_and_repeat_tradeoff(self):
        for x in self.data['rows']:
            if x['kind']=='repeat':
                self.assertTrue(all(x[a]['same_pole'] and x[a]['old_trace_intact'] for a in ('stock','raw','guard')))
            if x['kind']=='paraphrase':
                self.assertTrue(x['stock']['same_pole'] and x['guard']['distinct_poles'])
    def test_missing_source_signal(self):
        r=[x for x in self.data['rows'] if x['kind']=='contrast' and x['filtered_ids_equal']]
        self.assertEqual(len(r),16)
        self.assertTrue(all(x['filtered_cue_equal'] and not x['raw_ids_equal'] for x in r))
class PhysicalReceiptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import gzip
        f=Path(__file__).with_name('physical_receipt.json')
        cls.data=json.loads(f.read_text()) if f.exists() else json.loads(gzip.decompress(f.with_suffix('.json.gz').read_bytes()))
    def test_native_clock_coverage(self):
        r=self.data['cases']
        self.assertEqual(len(r),24)
        self.assertEqual(self.data['total_physical_ticks'],96)
        for x in r:
            self.assertEqual(x['final'],[4,4,4])
            for row in x['rows']:
                self.assertEqual(row['sll_updates'],0)
                self.assertEqual([b-a for a,b in zip(row['ticks_before'],row['ticks_after'])],[row['poles']+1]*3)
    def test_native_outcomes(self):
        r=[x for x in self.data['cases'] if x['kind']=='contrast']
        stock=[x for x in r if x['arm']=='stock'];guard=[x for x in r if x['arm']=='guard']
        self.assertEqual(len(stock),8);self.assertEqual(len(guard),8)
        self.assertTrue(all(x['same_pole'] and not x['old_trace_intact'] for x in stock))
        self.assertTrue(all(not x['same_pole'] and x['old_trace_intact'] for x in guard))
        self.assertEqual(sum(x['deferred'] for x in guard),4)
        self.assertTrue(all(x['rows'][1]['before']==x['rows'][1]['after'] for x in guard if x['deferred']))
if __name__=='__main__':unittest.main()
