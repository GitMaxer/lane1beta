"""No owner: prospective inventory and exact comparator safety."""
import copy,unittest
from run_integrated_v14_stock import inventory,compare,POLICIES
class T(unittest.TestCase):
    def test_inventory_and_locked_request(self):
        fit,rows,pair=inventory();self.assertEqual(len(fit),48);self.assertEqual(len(rows),8)
        self.assertEqual(sum(r['known'] is True for r in rows),4);self.assertEqual(sum(r['known']is False for r in rows),2)
        self.assertEqual(sum(r['kind']=='chronology'for r in rows),2)
        self.assertEqual(POLICIES['v14_locked_experimental_request'].learning,'residual')
    def test_comparator_strict_and_known_caller_only(self):
        a=dict(actual=dict(raw=[1,2]),ranks=[dict(full_vocabulary_count=50257)],receipts=[dict(frame=1)],events=[dict(stage='stimulus_vector',caller=['compute_clause_attractor_poles',123],vector='abc')])
        self.assertTrue(compare(a,a)['raw_exact'])
        b=copy.deepcopy(a);b['events'][0]['caller']=['vec',12]
        with self.assertRaises((ValueError,RuntimeError)):compare(a,b)
        self.assertTrue(compare(a,b,True)['normalized_exact']);self.assertFalse(compare(a,b,True)['raw_exact'])
        b['events'][0]['vector']='wrong'
        with self.assertRaises((ValueError,RuntimeError)):compare(a,b,True)
        b=copy.deepcopy(a);b['ranks'][0]['full_vocabulary_count']=1
        with self.assertRaises((ValueError,RuntimeError)):compare(a,b,True)
if __name__=='__main__':unittest.main()
