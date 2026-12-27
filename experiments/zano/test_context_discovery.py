import unittest
import random
from context_discovery import Router
class Tests(unittest.TestCase):
    def test_discovery(self):
        r=Router(2); self.assertEqual(r.route([1,0],True),0); self.assertEqual(r.route([0,1],True),1)
    def test_capacity(self):
        r=Router(1); r.train([1,0],1); self.assertIsNone(r.train([0,1],-1)); self.assertEqual(r.weights,[.1])
    def test_readonly(self):
        r=Router(2); self.assertIsNone(r.predict([1,0])); self.assertEqual(r.centers,[])
    def test_retention(self):
        r=Router(2); g=random.Random(42)
        for _ in range(200): r.train([1,g.uniform(-.1,.1)],1)
        for _ in range(20): r.train([g.uniform(-.1,.1),1],-1)
        self.assertLess(abs(1-r.predict([1,.05])),1e-8)
        self.assertLess(abs(-1-r.predict([.05,1])),.13)
        self.assertEqual(len(r.centers),2)
    def test_invalid(self):
        with self.assertRaises(ValueError): Router(2).route([0,0],True)
if __name__=='__main__': unittest.main()
