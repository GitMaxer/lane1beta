import copy,unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import encode
from adapter27 import Adapter
from search27 import panel,adjudicate,verify
from tiled28 import *
from scale_fixture import *
from bench28 import get_theta
from packed28 import Packed
from proof_only28 import verify_proof_only
class Tests(unittest.TestCase):
 def setUp(self):
  self.w=build_scale(78901,(256,4,4,24,16));self.a=Adapter(self.w,get_theta());self.q={q['kind']:q for q in panel(self.w)}
 def test_missing_product_omission_negative(self):
  p=prepare(self.a,self.q['missing_mix']);r,c,cert=bnb(p);d=dense(p);tr,tc=tiled(p)
  self.assertTrue(same(r,d) and same(d,tr));self.assertTrue(independent_certificate(p,cert));self.assertEqual(c['exact_count']+c['omitted_count'],p.total())
  f=adjudicate(p,self.q['missing_mix'],d);ar,_=active_only(p);bad=adjudicate(p,self.q['missing_mix'],ar)
  self.assertEqual(f['status'],'unobserved_product');self.assertEqual(bad['status'],'candidate_only');self.assertNotEqual(bad['candidate'],self.w['missing'])
 def test_tampered_omitted_coverage_and_cutoff(self):
  p=prepare(self.a,self.q['old']);r,c,cert=bnb(p);self.assertGreater(c['omitted_count'],0)
  independent,stats=verify_proof_only(p,cert);self.assertTrue(same(independent,r));self.assertEqual(stats['omitted_count'],c['omitted_count'])
  for mode in ('drop','count','cutoff','hash','authority'):
   z=copy.deepcopy(cert)
   if mode=='drop':z['prunes'].pop()
   if mode=='count':z['prunes'][0]['count']+=1
   if mode=='cutoff':z['prunes'][0]['cutoff']=r['runner_score']+1
   if mode=='hash':z['prunes'][0]['ids_sha']='bad'
   if mode=='authority':z['source_authority']=True
   with self.assertRaises((ValueError,TypeError,KeyError)):independent_certificate(p,z)
   with self.assertRaises((ValueError,TypeError,KeyError)):verify_proof_only(p,z)
 def test_ties_and_alias_ambiguity_exact(self):
  for k in ('alias_no_bound','mixed_existing','partial_distant'):
   p=prepare(self.a,self.q[k]);r,c,cert=bnb(p);d=dense(p);tr,tc=tiled(p)
   self.assertTrue(same(r,d) and same(tr,d));self.assertTrue(independent_certificate(p,cert))
   self.assertTrue(cert['max_omitted_upper'] is None or cert['max_omitted_upper']<d['runner_score']-EPS)
  self.assertEqual(adjudicate(prepare(self.a,self.q['alias_no_bound']),self.q['alias_no_bound'],dense(prepare(self.a,self.q['alias_no_bound'])))['status'],'cue_abstain')
 def test_actual_source_only_note_and_stale_preparation(self):
  for phase,ops in mutations(self.w):
   if phase in ('source_only_note','source_only_revoke','same_cas_aba'):
    p=prepare(self.a,self.q['distant']);r,c,cert=bnb(p);st=self.a.state;A=self.a.A;O=self.a.O
    d=self.a.update(ops);self.assertEqual(self.a.state[1:],st[1:]);self.assertGreater(self.a.state[0],st[0]);self.assertEqual(d['affected_anchors'],0);self.assertEqual(d['affected_routes'],0);self.assertIs(self.a.A,A);self.assertIs(self.a.O,O)
    with self.assertRaises(ValueError):bnb(p)
    with self.assertRaises(ValueError):independent_certificate(p,cert)
    with self.assertRaises(ValueError):verify_proof_only(p,cert)
    q=prepare(self.a,self.q['distant']);z,cc,new=bnb(q);self.assertTrue(same(z,r));self.assertNotEqual(cert['manifest_sha'],new['manifest_sha']);self.assertTrue(independent_certificate(q,new))
   else:self.a.update(ops)
 def test_weak_best_refused_local_distant_preserved(self):
  old=self.a.routes[self.w['distant']].wire()
  for phase,ops in mutations(self.w):
   self.a.update(ops);self.assertEqual(self.a.routes[self.w['distant']].wire(),old)
   if phase=='weak_competitor':
    p=prepare(self.a,self.q['old_revised']);r,c,cert=bnb(p);f=adjudicate(p,self.q['old_revised'],r);self.assertEqual(f['status'],'unqualified_product');self.assertTrue(independent_certificate(p,cert));break
 def test_immutable_prep_replacement_refuse(self):
  p=prepare(self.a,self.q['old']);r,c,cert=bnb(p)
  with self.assertRaises(ValueError):p.y.setflags(write=True)
  p.y=p.y.copy()
  with self.assertRaises(ValueError):tiled(p)
  with self.assertRaises(ValueError):independent_certificate(p,cert)
 def test_exact_packed_weight_groups_and_fallback(self):
  z=Packed(self.a)
  for k in ('old','missing_mix','alias_no_bound','mixed_existing','partial_distant'):
   p=prepare(self.a,self.q[k]);r,c=z.query(p);self.assertTrue(same(r,dense(p)));self.assertFalse(c['fallback'])
  q=dict(self.q['old']);q['y']=np.arange(1,self.a.m.width+1,dtype=float);p=prepare(self.a,q);r,c=z.query(p);self.assertTrue(c['fallback']);self.assertTrue(same(r,dense(p)))
  q=dict(self.q['old']);y=np.zeros(self.a.m.width);y[[0,63,64,127,128,255]]=[1.,-.3,1.,.3,-1.,-.3];q['y']=y;p=prepare(self.a,q);r,c=z.query(p);self.assertTrue(same(r,dense(p)))
 def test_packed_numeric_source_reuse_stale_proof(self):
  z=Packed(self.a);p=prepare(self.a,self.q['distant']);p0=z.pair;o0=z.obj
  name,ops=next(mutations(self.w));self.a.update(ops)
  with self.assertRaises(ValueError):z.query(p)
  z2=Packed(self.a,z);self.assertIs(z2.pair,p0);self.assertIs(z2.obj,o0)
  p2=prepare(self.a,self.q['distant']);r,c=z2.query(p2);self.assertTrue(same(r,dense(p2)))
  with self.assertRaises(ValueError):z2.pair.setflags(write=True)
if __name__=='__main__':unittest.main()
