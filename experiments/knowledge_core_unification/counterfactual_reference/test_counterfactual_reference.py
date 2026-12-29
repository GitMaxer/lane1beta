"""Independent exhaustive synthetic proof, no owner or external sources."""
import unittest
from collections import Counter
from counterfactual_reference import compile_balanced,choose,narrow,Program

class TestCounterfactual(unittest.TestCase):
    def test_exact_exhaustive(self):
        full,programs=compile_balanced()
        self.assertEqual(full.bit_count(),924)
        self.assertEqual(len(programs),286)
        zero,one,zd,od=Counter(),Counter(),Counter(),Counter()
        nodes=0
        def walk(live,spent,depth):
            nonlocal nodes
            nodes+=1
            if not live:return
            self.assertEqual(spent&~live,0)
            if live.bit_count()==1:
                w=live.bit_length()-1
                if spent:one[w]+=1;od[depth]+=1
                else:zero[w]+=1;zd[depth]+=1
                return
            self.assertLess(depth,15)
            p=choose(programs,live,spent,15-depth)
            self.assertIsNotNone(p)
            for bit in (False,True):
                walk(*narrow(live,spent,p.flip,bit),depth+1)
        walk(full,0,0)
        self.assertEqual(nodes,24023)
        self.assertEqual(len(zero),924)
        self.assertEqual(set(zero.values()),{1})
        self.assertEqual(zd,{12:924})
        self.assertEqual(len(one),924)
        self.assertEqual(set(one.values()),{12})
        self.assertEqual(od,{13:1602,14:9482,15:4})
    def test_guards(self):
        p=(Program((0,1),1),)
        for args in [(p,3,4,1),(p,-1,0,1),(p,True,0,1),(p,3,0,0),(p,3,0,16),(p,1<<924,0,1),(p+p,3,0,1),((Program((0,0),1),),3,0,1),((Program((0,1),-1),),3,0,1)]:
            with self.assertRaises(ValueError):choose(*args)
        for args in [(3,4,1,True),(3,0,-1,True),(3,0,1,None),(3,0,1,1)]:
            with self.assertRaises(ValueError):narrow(*args)
        with self.assertRaises(ValueError):compile_balanced(13,6)
        self.assertEqual(narrow(3,0,1,True),(3,2))
        self.assertEqual(narrow(3,2,1,False),(3,3))
        self.assertIsNone(choose(p,1,0,1))

if __name__=="__main__":unittest.main()
