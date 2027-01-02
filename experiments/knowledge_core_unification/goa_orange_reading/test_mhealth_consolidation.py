"""Small detached fixture checks; full raw data qualification separate."""
import unittest
import numpy as np
from .benchmark_mhealth_consolidation import (Window,load_policy,sample,make_source,caps,
    setup,read,plan,revision_control,descriptor)
from .fixtures import records

class ConsolidationTests(unittest.TestCase):
 def test_policy_source_split_and_descriptor(self):
  p=load_policy();a,b=p['splits']
  self.assertFalse(set(a['held'])&set(b['held']))
  for z in (a,b):
   self.assertEqual(len(set(z['fit'])|set(z['cal'])|set(z['held'])),10)
   self.assertFalse(set(z['fit'])&set(z['held']));self.assertFalse(set(z['fit'])&set(z['cal']));self.assertFalse(set(z['cal'])&set(z['held']))
  self.assertEqual(p['archive']['columns_zero_based']['chest_acceleration'],[0,1,2])
  x=np.arange(300,dtype=float).reshape(100,3);v=descriptor(x);self.assertEqual(v.shape,(8,));np.testing.assert_array_equal(v[:3],x.mean(0))
  rows=[Window(actor,act,i,f'{actor}-{act}-{i}',np.random.default_rng(actor*100+act*10+i).normal(size=(3,8)))for actor in (1,2)for act in (1,12)for i in range(5)]
  y=sample(rows,{1},3,withhold=12);self.assertEqual(len(y),3);self.assertTrue(all(x.actor==1 and x.activity==1 for x in y))
 def test_exact_cap_and_current_revision(self):
  rows=[Window(1,1,i,f's{i}',np.random.default_rng(i).normal(size=(3,8)))for i in range(16)]
  b,encode=make_source(rows,20270102);cap=caps(b,len(rows));c=encode(rows[0]);sessions={}
  for mode in ('direct','hybrid','full','residual'):
   s,p,r,n,build=setup(b,c,mode,cap);self.assertEqual(n,0 if mode=='direct'else cap['role'if mode=='hybrid'else mode]);sessions[mode]=(s,p,r)
  for scope in ('all','alternating'):
   for t in (.2,.6,.85,.96):
    a=plan(b,c,scope,0);d,_=read(*sessions['direct'],c,a,'direct',scope,t)
    for mode in ('hybrid','full','residual','consolidated'):
     owner=sessions['residual'if mode=='consolidated'else mode];r,_=read(*owner,c,a,mode,scope,t);self.assertEqual(records(r),records(d));owner[0].qualify_result(r,activation=a)
  r=revision_control(b,rows,encode,cap,20270102);self.assertEqual(r['unrelated_pages_identical'],15);self.assertEqual(r['old_or_foreign_refusals'],3);self.assertEqual(r['new_exact_reads'],8)
