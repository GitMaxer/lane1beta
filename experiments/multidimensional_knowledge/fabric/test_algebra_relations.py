import unittest
from algebra_relations import *
class Tests(unittest.TestCase):
    def test_identified(self):
        a=np.array([[1,1,0],[0,1,1]])
        b=np.array([3,4]);q=np.array([[1,2,1],[1,0,0]])
        self.assertEqual(solve_predict(a,b,q,5).tolist(),[2,-1])
    def test_inconsistent(self):
        self.assertIsNone(solve_predict(np.array([[1],[1]]),np.array([0,1]),np.array([[1]]),2))
    def test_full_rank(self):
        rng=np.random.default_rng(411)
        for p in (2,3,5):
            for _ in range(20):
                a=np.eye(5,dtype=int); w=rng.integers(0,p,5);q=rng.integers(0,p,(20,5))
                self.assertTrue(np.array_equal(solve_predict(a,w,q,p),q@w%p))
    def test_hidden(self):
        y,fit,val,test=world(SEEDS[0])
        self.assertTrue(np.all(local_alg(fit,y[fit,:,6],5,val,y[val,:,6])<0))
    def test_subspace(self):
        y,fit,val,test=world(SEEDS[0])
        q=global_alg(fit,y[fit,:,2],2,val,y[val,:,2])
        self.assertTrue(np.all(q[q>=0]==y[q>=0,0,2]))
if __name__=='__main__':unittest.main()
