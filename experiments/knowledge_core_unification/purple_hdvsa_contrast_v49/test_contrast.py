import unittest
from contrast import rectangle
def grid(xs,targets=(7,8,8,7),eventful=True):
    return [dict(cell=[i//2,i%2],source=str(i),group='one',x=x,eventful=eventful,target=t,rival_scores=[0.,0.]) for i,(x,t) in enumerate(zip(xs,targets))]
class Contrast(unittest.TestCase):
    def test_exact_distinct_additive(self):
        r=rectangle(grid([[0,0],[0,1],[1,0],[1,1]]),factor_names=['role','filler'],rivals=[7,8],w=[0,0])
        self.assertEqual(r['distinct_pair_count'],6);self.assertTrue(r['exact_annihilator']);self.assertTrue(r['affine_bound']['all_strict_positive_impossible_exact'])
    def test_true_interaction(self):
        rows=grid([[1],[-1],[-1],[1]])
        for r in rows:r['rival_scores']=[r['x'][0],0]
        r=rectangle(rows,factor_names=['role','filler'],rivals=[7,8],w=[1])
        self.assertEqual(r['positive_target_margins'],4);self.assertEqual(r['delta_norm'],4)
    def test_template_not_checkerboard(self):
        rows=grid([[0,0],[0,1],[1,0],[1,1]],targets=(7,8,7,8))
        r=rectangle(rows,factor_names=['template','filler'],rivals=[7,8])
        self.assertFalse(r['checkerboard_rivals']);self.assertIsNone(r['affine_bound'])
        with self.assertRaises(ValueError):rectangle(rows,factor_names=['template','filler'],rivals=[7,8],w=[0,0])
    def test_missing_event(self):
        rows=grid([[1],[-1],[-1],[1]]);rows[0]['eventful']=False
        self.assertEqual(rectangle(rows,factor_names=['role','filler'])['status'],'UNASSESSED_MISSING_EVENT_OR_VECTOR')
    def test_cross_owner(self):
        rows=grid([[1],[-1],[-1],[1]]);rows[0]['group']='other'
        with self.assertRaises(ValueError):rectangle(rows,factor_names=['role','filler'])
    def test_unverified_affine(self):
        with self.assertRaises(ValueError):rectangle(grid([[1],[-1],[-1],[1]]),factor_names=['role','filler'],rivals=[7,8],w=[1])
    def test_duplicate_source(self):
        rows=grid([[1],[-1],[-1],[1]]);rows[0]['source']=rows[1]['source']
        with self.assertRaises(ValueError):rectangle(rows,factor_names=['role','filler'])
if __name__=='__main__':unittest.main()
