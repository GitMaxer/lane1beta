import unittest,itertools
from hashlib import sha256
from ..purple_hkb_deep_law_jan01.models import SHAPE
from .packed import HexSet,VarSet,Cells
class Tests(unittest.TestCase):
    def test_exact_hash_membership(self):
        keys=[sha256(str(i).encode()).hexdigest()for i in range(1000)]
        a=HexSet.make(keys);self.assertEqual(a.tuple(),tuple(sorted(keys)));self.assertTrue(all(k in a for k in keys));self.assertTrue(all(sha256(str(i).encode()).hexdigest()not in a for i in range(1000,2000)));self.assertFalse('G'*64 in a)
    def test_text_chronology_no_projection_collision(self):
        x=[(str(i%7),'c'+str(i%13),i,'x'+str(i),'fit')for i in range(500)];z=VarSet.make(x,'json')
        self.assertTrue(all(v in z for v in x));self.assertTrue(all((*v[:-1],'validate')not in z for v in x))
        w=VarSet.make(('alpha','alpha-x','β','β-1'),'text');self.assertTrue('β'in w);self.assertFalse('alph'in w);self.assertFalse('β-2'in w)
    def test_exact_all_categorical_cells(self):
        xs=list(itertools.product(*[range(n)for n in SHAPE]));a=Cells.make(xs[::2]);self.assertTrue(all((x in a)==(i%2==0)for i,x in enumerate(xs)));self.assertFalse((0,0,0,0,0,2)in a)
if __name__=='__main__':unittest.main()
