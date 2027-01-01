import unittest,itertools
from .region_bank import Region
from ..purple_hkb_deep_law_jan01.models import SHAPE
class RegionTests(unittest.TestCase):
    def test_exact_conjunction_with_marginal_overlap(self):
        r=Region(((0,(2,3)),(1,(2,3))));all_cells=list(itertools.product(*[range(n)for n in SHAPE]));old=[x for x in all_cells if not r.contains(x)];new=[x for x in all_cells if r.contains(x)];self.assertEqual(len(new)*4,len(all_cells));self.assertEqual({x[0]for x in old},set(range(4)));self.assertEqual({x[1]for x in old},set(range(4)));self.assertFalse(r.contains((3,1,1,1,1,1)));self.assertFalse(r.contains((1,3,1,1,1,1)))
    def test_bad_region_and_wrong_input(self):
        for v in (((0,(1,)),),((0,(1,)),(0,(2,))),((1,(0,1,2,3)),(2,(1,))),((0,(3,1)),(2,(1,)))):self.assertRaises(ValueError,Region,v)
        r=Region(((0,(1,)),(1,(2,))));self.assertRaises(ValueError,r.contains,(1,2,4,0,0,0))
if __name__=='__main__':unittest.main()
