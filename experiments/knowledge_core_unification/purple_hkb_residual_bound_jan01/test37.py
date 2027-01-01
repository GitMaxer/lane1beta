import unittest,itertools
from types import SimpleNamespace
from model32 import identity,N
from source32 import uniform,Field,FACETS
from source35 import maskfield
from pair34 import pair_query
from bound37 import certify,retained
class Tests(unittest.TestCase):
 def cal(self):
  a=identity();b=identity();b=dict(b,parts=tuple(dict(p,bias=(.04,0.,0.)) for p in b['parts']));return SimpleNamespace(cap=SimpleNamespace(policy={'models':{'sparse':(a,b)}}),policy={'pair_table':{'sparse':{'0-1':{'threshold':.004},'1-0':{'threshold':.004}}}})
 def test_exact_conservative_bound_all_vertex_completions(self):
  x=uniform();y=Field(tuple((i,59,(1.,0.,0.)) for i in FACETS[:5]));p=SimpleNamespace(before=x,after=y);types=(0,1);keys=('a','b');a=tuple((1,j) for j in range(5,N));cal=self.cal();b=certify(cal,p,types,keys,a);self.assertTrue(b['all_impossible']);self.assertTrue(all(q['conservative_lower']>q['threshold'] for v in b['comparisons'] for q in v['ordered']));vertices=tuple((l,z) for l in (0,63) for z in ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.)));n=0
  for values in itertools.product(vertices,repeat=3):
   f=Field(y.rows+tuple((i,l,z) for i,(l,z) in zip(FACETS[5:],values)));q=SimpleNamespace(before=x,after=f);retained(p,q,cal.cap.policy['models']['sparse'],types);r=pair_query(cal,dict(status='current',keys=keys,types=types,measurement=q,exemplars=()),'sparse');self.assertIsNone(r['preferred']);n+=1
  self.assertEqual(n,216)
 def test_known_good_candidate_never_all_blocked_and_changed_old_refuses(self):
  x=uniform();y=maskfield(x,31);p=SimpleNamespace(before=x,after=y);a=tuple((1,j) for j in range(5,N));cal=self.cal();b=certify(cal,p,(0,1),('a','b'),a);self.assertFalse(b['all_impossible']);changed=Field(((FACETS[0],60,(1.,0.,0.)),)+y.rows[1:]);self.assertRaises(ValueError,retained,p,SimpleNamespace(before=x,after=changed),cal.cap.policy['models']['sparse'],(0,1))
 def test_conservative_maximum_support_and_duplicate_offer(self):
  x=maskfield(uniform(),15);y=maskfield(uniform(),15);p=SimpleNamespace(before=x,after=y);cal=self.cal();b=certify(cal,p,(0,1),('a','b'),());self.assertTrue(b['all_impossible']);self.assertTrue(all(q['impossible_reason']=='insufficient_maximum_possible_support' for v in b['comparisons'] for q in v['ordered']));self.assertRaises(ValueError,certify,cal,p,(0,1),('a','b'),((0,4),(0,4)))
if __name__=='__main__':unittest.main()
