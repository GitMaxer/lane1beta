import unittest
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,_receipt
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from fixtures import *
from active import *
class Tests(unittest.TestCase):
 def setUp(self):self.w=build(75901,('a','b'));self.s=self.w['snapshot'];self.b=self.w['body'];self.case=self.w['cases'][0];self.scope,self.qid=location(self.w,self.case,'a')
 def wire(self,asked):return encode(frame(self.s,self.case['q'],self.scope,self.qid,asked))
 def test_actual_hidden_observation_and_foreign(self):
  before=self.wire(())
  observe(self.w,self.case,'b','context') # actual valid but different query ID
  self.assertEqual(frame(self.s,self.case['q'],self.scope,self.qid,())['remaining'],len(self.w['paths']))
  with self.assertRaises(ValueError):verify(self.b,self.w['tag'],self.case['q'],self.scope,self.qid,(),before)
  observe(self.w,self.case,'a','context')
  with self.assertRaises(ValueError):self.wire(())
  x=self.wire(('context',));self.assertTrue(verify(self.b,self.w['tag'],self.case['q'],self.scope,self.qid,('context',),x))
  with self.assertRaises(ValueError):verify(self.b,self.w['tag'],self.case['q'],self.scope,self.qid,('context','context'),x)
 def test_mixed_and_weak_competitor(self):
  p=self.w['paths'][0];q=next(z for z in self.w['paths'] if z.context!=p.context)
  c=dict(self.case);c['external']=dict(c['external']);c['external']['context']=((p.context,q.context),True)
  observe(self.w,c,'a','context')
  x=read_obs(self.b,self.scope,self.qid,'context');self.assertEqual(x['status'],'conflict')
  f=frame(self.s,c['q'],self.scope,self.qid,('context',));self.assertEqual(f['status'],'conflicting_observations');self.assertEqual(f['remaining'],0)
 def test_same_endpoint_retains_paths(self):
  group={}
  for p in self.w['paths']:group.setdefault(p.endpoint,[]).append(p)
  p=next(x for x in group.values() if len(x)>1)
  c=dict(self.case);c['external']=dict(c['external']);c['external']['endpoint']=((p[0].endpoint,),False);observe(self.w,c,'a','endpoint')
  f=frame(self.s,c['q'],self.scope,self.qid,('endpoint',))
  self.assertGreaterEqual(f['remaining'],2);self.assertEqual(f['status'],'ambiguous_paths')
 def test_actual_revoke_admits_no_stale_candidate(self):
  asked=[];last=None
  for k in QUESTIONS:
   observe(self.w,self.case,'a',k);asked.append(k);f=frame(self.s,self.case['q'],self.scope,self.qid,asked)
   if f['status']=='candidate_only':last=k;break
  self.assertIsNotNone(last);x=encode(f);state=self.s.state
  receipt=read_obs(self.b,self.scope,self.qid,last)['pins'][0]
  self.s.update((Revoke(receipt),))
  self.assertEqual(self.s.state[1:],state[1:]);self.assertGreater(self.s.state[0],state[0])
  with self.assertRaises(ValueError):verify(self.b,self.w['tag'],self.case['q'],self.scope,self.qid,asked,x)
  f2=frame(self.s,self.case['q'],self.scope,self.qid,asked);self.assertEqual(f2['status'],'ambiguous_paths');self.assertGreater(f2['remaining'],1)
 def test_same_cas_ABA_stale(self):
  before=self.wire(());st=self.s.state
  ops=operations(self.w,self.case,'b','context');rep=KnowledgeBody.loads(self.b.owner.dumps());pins=tuple(rep.write(x.packet,expected_prior=None).receipt for x in ops);del rep
  self.s.update(ops+tuple(Revoke(p) for p in pins));self.assertEqual(self.s.state[1:],st[1:]);self.assertGreater(self.s.state[0],st[0])
  with self.assertRaises(ValueError):verify(self.b,self.w['tag'],self.case['q'],self.scope,self.qid,(),before)
  self.assertEqual(frame(self.s,self.case['q'],self.scope,self.qid,())['remaining'],len(self.w['paths']))
 def test_missing_source_edge_refuses_even_qualified_observations(self):
  p=self.w['paths'][0];key=p.edges[0];prior=self.s.edges[key][1]['pins'][0]
  self.s.update((Revoke(prior),));observe(self.w,self.case,'a','context')
  f=frame(self.s,self.case['q'],self.scope,self.qid,('context',));self.assertEqual(f['status'],'unresolved_refusal');self.assertEqual(f['remaining'],0)
 def test_coherent_false_qualified_not_detectable(self):
  c=self.w['cases'][-1];scope,ident=location(self.w,c,'a');asked=[]
  for k in QUESTIONS:observe(self.w,c,'a',k);asked.append(k)
  f=frame(self.s,c['q'],scope,ident,asked);self.assertEqual(f['status'],'candidate_only');self.assertEqual(f['support'],tuple(p.wire() for p in c['observed']));self.assertNotEqual(f['support'],tuple(p.wire() for p in c['truth']));self.assertFalse(f['source_authority'])
if __name__=='__main__':unittest.main()
