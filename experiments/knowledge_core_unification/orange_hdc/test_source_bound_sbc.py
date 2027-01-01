import unittest,numpy as np
from source_bound_sbc import transform,similarity,audit
class SourceSBC(unittest.TestCase):
    def test_exact_inverse_and_sparse_same_slot(self):
        r=np.random.default_rng(131);n=16;bl=32;k=('scope','giver','person','Ada','north','partner')
        a=tuple(tuple(map(int,x))for x in r.integers(0,bl,(4,n)));b=tuple(tuple(map(int,x))for x in r.integers(0,bl,(4,n)))
        for seed in range(4):
            aa=transform(a,k,n,bl,seed);bb=transform(b,k,n,bl,seed)
            self.assertEqual(transform(aa,k,n,bl,seed,True),a)
            for s in range(4):self.assertEqual(similarity(aa[s],bb[s],n,bl,s),similarity(a[s],b[s],n,bl,s))
        inactive=tuple((round(.5*(bl-1))+3*i)%bl for i in range(n));a=(a[0],inactive,a[2],a[3]);self.assertEqual(transform(a,k,n,bl,1)[1],inactive)
        rows=[dict(episode_id=0,codes=a,key=k,salience=.5),dict(episode_id=1,codes=b,key=k,salience=.5)]
        self.assertEqual(len(audit(rows,n,bl)),4)
