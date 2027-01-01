"""Small hook/analysis regression; these tests are mechanical, not biology."""
import unittest
import torch
import torch.nn.functional as F
from .wave23_ordered_skills import factorial
from ..blue_wave17_hypergraph.native_candidate import hasharray

class SON:
    def reset_for_new_stimulus(self,x):self.x=x.clone()

class Fixture:
    def __init__(self):
        self.A=torch.eye(64)[0];self.B=torch.eye(64)[1];self.son_column=SON();self.events=[]
    def compute_clause_attractor_poles(self,prompt):
        self.last_selected_ca3_pole_indices=[0,1]
        return [self.A.clone(),self.B.clone()]
    def _record_pole_telemetry_from_vectors(self,out,res):
        self.last_selected_ca3_pole_indices=[0 if torch.equal(p,self.A)else 1 if torch.equal(p,self.B)else -1 for p in out]
    def _single_tick_cortical_step(self,x):self.events.append(x.clone())
    def _prepare_language_sequence(self,q,poles,fast=True):
        self._single_tick_cortical_step(q)
        self._single_tick_cortical_step(poles[1])
        self._single_tick_cortical_step(F.normalize(torch.roll(poles[-1],1,-1),dim=0))
        return 0
    @staticmethod
    def _decoder_query(q,p):return F.normalize(torch.stack(p).sum(0),dim=0)
    def _prepare_language_query(self,prompt):
        p=self.compute_clause_attractor_poles(prompt);return p[0],p,self._prepare_language_sequence(p[0],p)
    def _synthesize_neural_beam_search(self,q_vec,l5_vec):
        return q_vec.clone(),l5_vec.clone()
    def _language_token_distribution(self,*args,**kwargs):raise NotImplementedError()
    def gen(self,prompt):
        q,p,_=self._prepare_language_query(prompt)
        self.son_column.reset_for_new_stimulus(q)
        return self._synthesize_neural_beam_search(self._decoder_query(q,p),F.normalize(torch.roll(q,1,-1),dim=0))

class Code:
    def visible(self,p):
        return (p,())if p in ('a','b')else None

class Tests(unittest.TestCase):
    def setUp(self):
        self.x=Fixture();A,B=self.x.A,self.x.B
        self.bank={'a':(A,0,hasharray(A.numpy()),1.),'b':(B,1,hasharray(B.numpy()),1.)}
    def arm(self,mode,prompt='a; b',bank=None):
        self.x.events.clear();r=[]
        with factorial(self.x,Code(),self.bank if bank is None else bank,mode,r):q,l5=self.x.gen(prompt)
        return r,q,l5,list(self.x.events)
    def test_exact_factorial(self):
        p,q,l,e=self.arm('AB_A');r,q2,l2,e2=self.arm('BA_A')
        self.assertTrue(torch.equal(q,q2)and torch.equal(l,l2))
        self.assertTrue(torch.equal(e[0],e2[1])and torch.equal(e[1],e2[0])and torch.equal(e[2],e2[2]))
        self.assertEqual(p[0]['son_sha'],r[0]['son_sha'])
        self.assertEqual(p[0]['mesh_query_sha'],r[0]['mesh_query_sha'])
    def test_positional_and_motor(self):
        p,q,l,e=self.arm('AB_A');r,q2,l2,e2=self.arm('AZ_A')
        self.assertTrue(torch.equal(q,q2)and torch.equal(l,l2)and torch.equal(e[0],e2[0])and torch.equal(e[2],e2[2]))
        self.assertFalse(torch.equal(e[1],e2[1]))
        s,q3,l3,e3=self.arm('AB_B')
        self.assertTrue(torch.equal(q,q3)and torch.equal(e[0],e3[0])and torch.equal(e[1],e3[1]))
        self.assertFalse(torch.equal(l,l3))
    def test_failure_and_restore(self):
        orig=Fixture.compute_clause_attractor_poles
        r,q,l,e=self.arm('AB_A','unobserved; b')
        self.assertFalse(r[0]['qualified'])
        self.assertIs(Fixture.compute_clause_attractor_poles,orig)
        r,q,l,e=self.arm('AB_A',bank={'a':self.bank['a'],'b':self.bank['a']})
        self.assertFalse(r[0]['qualified'])
        self.assertIs(Fixture.compute_clause_attractor_poles,orig)

if __name__=='__main__':unittest.main()
