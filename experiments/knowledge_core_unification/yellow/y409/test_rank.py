from itertools import product
import unittest
from .rank import rank_limit,exact_leave_one_out
class Test(unittest.TestCase):
 def test_exact_ties(self):
    for n in range(2,7):
        for v in product(range(3),repeat=n):
            for k in range(1,n):self.assertLessEqual(exact_leave_one_out(list(v),k),k)
 def test_group_not_repetition(self):
    g={str(i):[20+i,21+i] for i in range(15)}
    self.assertEqual(rank_limit(g,'1/16')['total'],20);r=rank_limit(g,'1/20');self.assertEqual(r['total'],0);self.assertEqual(r['source_groups'],15);self.assertFalse(r['authority'])
    self.assertEqual(rank_limit({'a':[3],'b':[4],'c':[6]},'1/4')['conditional_rank_bound'],'1/4')
    with self.assertRaises(ValueError):rank_limit({'a':[3],'b':[4,5]},'1/4')
if __name__=='__main__':unittest.main()
