import unittest
from unified_dynamics import Engine

def run(**kw):
    e=Engine([[0,0],[2,0]],[[1,1],[3,1]],[(0,1,.1)],**kw)
    out=[e.tick([1 if t<50 else 0,0]) for t in range(200)]
    return e,out

class Tests(unittest.TestCase):
    def test_delay(self):
        _,out=run()
        self.assertEqual([x[1] for x in out[:3]],[0,0,0])
        self.assertGreater(out[3][1],0)
    def test_determinism(self):
        self.assertEqual(run()[1],run()[1])
    def test_chemistry(self):
        self.assertNotEqual(run()[1],run(chemistry=False)[1])
    def test_metabolism(self):
        self.assertNotEqual(run()[1],run(metabolism=False)[1])
    def test_bounds(self):
        e,out=run()
        self.assertTrue(all(0<=v<=1 for row in out for v in row))
        self.assertTrue(all(0<=v<=1 for v in e.energy+e.bound+e.available))
    def test_silence(self):
        e=Engine([[1]],[[1]],[])
        self.assertEqual([e.tick([0]) for _ in range(20)],[(0.,)]*20)
if __name__=="__main__": unittest.main()
