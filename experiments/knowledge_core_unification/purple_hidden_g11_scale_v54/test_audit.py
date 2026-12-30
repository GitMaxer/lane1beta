import unittest
from audit import geometry,compare,need
class Test(unittest.TestCase):
    def test_exact_annihilator(self):
        r=geometry([(0,0),(0,1),(1,0),(1,1)])
        self.assertEqual(r['distinct_pairs'],6);self.assertEqual(r['delta'],0)
    def test_signed_nonzero(self):self.assertEqual(geometry([(1,),(-1,),(-1,),(1,)])['delta'],4)
    def test_missing(self):self.assertIsNone(geometry([(1,),None,(1,),(1,)]))
    def test_shape(self):
        with self.assertRaises(ValueError):geometry([(0,),(1,2),(1,),(1,)])
    def test_not_new_owner(self):
        with self.assertRaises(ValueError):compare({'run':'4051-256'},{'run':'4057-512'})
if __name__=='__main__':unittest.main()
