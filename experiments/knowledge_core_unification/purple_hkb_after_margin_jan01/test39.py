import unittest,itertools
from types import SimpleNamespace
from model32 import identity,N
from source32 import uniform,Field,FACETS
from source35 import maskfield
from pair34 import pair_query
from bound37 import certify
from margin39 import margin_certify
class Tests(unittest.TestCase):
 def cal(self,bias):
  a=identity();b=identity();b=dict(b,parts=tuple(dict(p,bias=(bias,0.,0.)) for p in b['parts']));return SimpleNamespace(cap=SimpleNamespace(policy={'models':{'sparse':(a,b)}}),policy={'pair_table':{'sparse':{'0-1':{'threshold':.004},'1-0':{'threshold':.004}}}})
 def qry(self,cal,p):return pair_query(cal,dict(status='current',keys=('a','b'),types=(0,1),measurement=p,exemplars=()),'sparse')
 def test_near_identical_margin_all_unknown_vertex_completions(self):
  x=uniform();y=maskfield(x,31);p=SimpleNamespace(before=x,after=y);a=tuple((1,j) for j in range(5,N));cal=self.cal(.001);self.assertFalse(certify(cal,p,(0,1),('a','b'),a)['all_impossible']);b=margin_certify(cal,p,(0,1),('a','b'),a);self.assertTrue(b['all_impossible']);self.assertEqual(b['subset_count'],8);self.assertTrue(all(any('optimistic_margin_upper_below_required_gap' in q['impossible_reason'] for q in z['ordered']) for z in b['comparisons'] if z['feasible']));vertices=tuple((l,z) for l in (0,63) for z in ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.)));n=0
  for values in itertools.product(vertices,repeat=3):
   f=Field(y.rows+tuple((i,l,z) for i,(l,z) in zip(FACETS[5:],values)));self.assertIsNone(self.qry(cal,SimpleNamespace(before=x,after=f))['preferred']);n+=1
  self.assertEqual(n,216)
 def test_dilution_later_measurement_wins(self):
  x=uniform();y=Field(tuple((i,39,z) for i,l,z in x.rows[:5]));p=SimpleNamespace(before=x,after=y);a=tuple((1,j) for j in range(5,N));cal=self.cal(-.4);self.assertIsNone(self.qry(cal,p)['preferred']);self.assertFalse(certify(cal,p,(0,1),('a','b'),a)['all_impossible']);m=margin_certify(cal,p,(0,1),('a','b'),a);self.assertFalse(m['all_impossible']);f=Field(y.rows+x.rows[5:]);r=self.qry(cal,SimpleNamespace(before=x,after=f));self.assertEqual(r['preferred'],'a');self.assertTrue(any(z['feasible'] and not z['all_candidates_impossible'] for z in m['comparisons']))
 def test_before_unlock_unsupported(self):
  x=maskfield(uniform(),31);p=SimpleNamespace(before=x,after=x);m=margin_certify(self.cal(.001),p,(0,1),('a','b'),((0,5),(1,5)));self.assertFalse(m['all_impossible']);self.assertEqual(m['status'],'unsupported_remaining_before_unlock')
if __name__=='__main__':unittest.main()
