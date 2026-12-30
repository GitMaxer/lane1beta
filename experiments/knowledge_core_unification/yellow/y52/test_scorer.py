import unittest,torch
from scorer import Plan
class Test(unittest.TestCase):
    def make(self):
        P=torch.eye(64)[:3];S=torch.zeros(3,2048);S[0,2]=.95;S[1,3]=1.2;S[2,5]=1.;A=torch.ones(3);U=torch.ones(2048)
        return P,S,A,U
    def test_exact_closed(self):
        P,S,A,U=self.make();p=Plan(P,S,A,U);self.assertTrue(p.validate_closed_batch(p.fingerprint));q=P[0].clone();s=S[0].clone()
        self.assertEqual(p.score(q,s,eligible=[0])["top_ids"].tolist(),[0]);self.assertFalse(p.score(q,s)["execution_permitted"])
        old=p.score(q,s)["scores"].clone();S[0,9]=1.;self.assertTrue(torch.equal(old,p.score(q,s)["scores"]))
    def test_mutation(self):
        p=Plan(*self.make());p.weighted[0,0]=1.
        with self.assertRaises(ValueError):p.validate_closed_batch(p.fingerprint)
    def test_scope_and_digest(self):
        p=Plan(*self.make())
        with self.assertRaises(ValueError):p.validate_closed_batch("a"*64)
        with self.assertRaises(ValueError):p.score(p.P[0],p.S[0],eligible=[0,0])
if __name__=="__main__":unittest.main()
