import unittest,numpy as np
from collision_aware_sbc import rank,stats,MODES
from source_bound_sbc import rank as raw_rank
class CollisionAware(unittest.TestCase):
    def test_raw_parity_and_label_independence(self):
        r=np.random.default_rng(133);n=16;bl=32;k=('scope','giver','person','Ada','north','partner')
        rows=[dict(episode_id=i,codes=tuple(tuple(map(int,x))for x in r.integers(0,bl,(4,n))),key=k,salience=.5)for i in range(20)]
        q=rows[0]['codes'];a=rows[1:]
        self.assertEqual(rank(q,a,n,bl,'raw')[0],raw_rank(q,a,n,bl))
        for mode in MODES:
            x=rank(q,a,n,bl,mode)
            y=rank(q,[{**v,'key':('unrelated',)}for v in a],n,bl,mode)
            self.assertEqual(x,y)
        z=stats(a,n,bl);self.assertAlmostEqual(sum(z['weights']),4.)
