import unittest
from experiments.knowledge_core_unification.hkb.contract import encode
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from provider25 import *
from corroborate import *
class Tests(unittest.TestCase):
 def setUp(self):self.w=build(76901,('x','y'));self.s=self.w['snapshot'];self.b=self.w['body'];self.reg=self.w['registry'];self.case=self.w['cases'][0];self.scope,self.qid=location(self.w,self.case,'x')
 def f(self,asked,mode='strict',case=None,reg=None):
  c=self.case if case is None else case;sc,ident=location(self.w,c,'x');return frame(self.s,c['q'],reg or self.reg,sc,ident,asked,mode)
 def test_same_domain_is_not_two_sources(self):
  asked=(('context','a'),('context','alias'))
  for a in asked:observe(self.w,self.case,'x',a)
  strict=self.f(asked);naive=self.f(asked,'channel_count');self.assertEqual(strict['remaining'],strict['pre_count']);self.assertEqual(strict['claims'][0]['status'],'uncorroborated');self.assertLess(naive['remaining'],naive['pre_count']);self.assertEqual(naive['claims'][0]['domains'],('domain-A','domain-A'))
  observe(self.w,self.case,'x',('context','b'));strict=self.f(asked+(('context','b'),));self.assertEqual(strict['claims'][0]['status'],'corroborated');self.assertEqual(len(set(strict['claims'][0]['domains'])),2)
 def test_same_group_names_not_independent(self):
  v=self.case['truth'][0].context;name='context'
  for c in ('a','b'):
   ops=[]
   for n in (0,1):
    event=self.qid+'-reused-group-'+c;ops.append(Write(packet(event,f'shared-group-{n}',self.qid,'observe-context',v,EMPTY,self.w['edgefield'],(self.scope,'query-evidence-'+c,0)),None))
   self.s.update(tuple(ops))
  x=self.f((('context','a'),('context','b')));self.assertEqual(x['claims'][0]['status'],'uncorroborated');self.assertEqual(x['remaining'],x['pre_count'])
 def test_weak_conflict_no_majority(self):
  c=self.w['cases'][6];name=next(q for q in QUESTIONS if c['truth'][0].val(q)!=c['adversary'][0].val(q));asked=tuple((name,x) for x in ('b','c','a'))
  for a in asked:observe(self.w,c,'x',a)
  f=self.f(asked,case=c);self.assertEqual(f['status'],'conflicting_observations');self.assertEqual(f['remaining'],0);self.assertEqual(f['observations'][-1]['status'],'weak')
 def test_actual_hidden_third_channel_rejected_no_majority(self):
  c=self.w['cases'][4];name=next(q for q in QUESTIONS if c['truth'][0].val(q)!=c['adversary'][0].val(q));a=((name,'a'),(name,'c'),(name,'b'))
  for k in a:observe(self.w,c,'x',k)
  with self.assertRaises(ValueError):self.f(a[:2],case=c)
  self.assertEqual(self.f(a,case=c)['status'],'conflicting_observations')
 def test_colluding_distinct_domains_remain_nonidentifiable(self):
  c=self.w['cases'][5];asked=[]
  # Diagnostic all route probes use source actual receipt, outside policy CAP.
  # Use exact complete evidence narrow to prove all colluders can create a wrong unique path.
  for q in QUESTIONS:
   for ch in ('a','b'):
    a=(q,ch);observe(self.w,c,'x',a);asked.append(a)
  sc,ident=location(self.w,c,'x');obs=tuple(read_channel(self.b,self.reg,sc,ident,*a) for a in asked)
  p,status,cx=constrain(self.w['paths'],obs,'strict')
  self.assertEqual(status,'candidate_only');self.assertEqual(p,c['adversary']);self.assertNotEqual(p,c['truth'])
  # Additional honest independent route disagrees; no majority.
  name=next(q for q in QUESTIONS if c['truth'][0].val(q)!=c['adversary'][0].val(q));observe(self.w,c,'x',(name,'c'));obs=obs+(read_channel(self.b,self.reg,sc,ident,name,'c'),)
  self.assertEqual(constrain(self.w['paths'],obs,'strict')[1],'conflicting_observations')
 def test_current_frame_revoke_and_registry_guard(self):
  a=(('context','a'),('context','b'))
  for k in a:observe(self.w,self.case,'x',k)
  f=self.f(a);raw=encode(f);st=self.s.state
  self.assertTrue(verify(self.b,self.w['tag'],self.case['q'],self.reg,self.scope,self.qid,a,'strict',raw))
  alt=Registry(self.reg.owner,(('a','domain-A'),('alias','domain-X'),('b','domain-B'),('c','domain-C')))
  with self.assertRaises(ValueError):verify(self.b,self.w['tag'],self.case['q'],alt,self.scope,self.qid,a,'strict',raw)
  with self.assertRaises(ValueError):self.f(a,reg=Registry('foreign-owner'))
  self.s.update((Revoke(f['observations'][1]['pins'][0]),));self.assertEqual(self.s.state[1:],st[1:]);self.assertGreater(self.s.state[0],st[0])
  with self.assertRaises(ValueError):verify(self.b,self.w['tag'],self.case['q'],self.reg,self.scope,self.qid,a,'strict',raw)
  g=self.f(a);self.assertEqual(g['claims'][0]['status'],'uncorroborated');self.assertGreater(g['remaining'],f['remaining'])
 def test_same_cas_ABA_and_foreign_query(self):
  raw=encode(self.f(()));st=self.s.state;ops=packets(self.w,self.case,'y','context','a');rep=KnowledgeBody.loads(self.b.owner.dumps());pins=tuple(rep.write(x.packet,expected_prior=None).receipt for x in ops);del rep
  self.s.update(ops+tuple(Revoke(p) for p in pins));self.assertEqual(self.s.state[1:],st[1:]);self.assertGreater(self.s.state[0],st[0]);self.assertEqual(self.f(())['remaining'],len(self.w['paths']))
  with self.assertRaises(ValueError):verify(self.b,self.w['tag'],self.case['q'],self.reg,self.scope,self.qid,(),'strict',raw)
  observe(self.w,self.case,'y',('role0','a'));self.assertEqual(self.f(())['remaining'],len(self.w['paths']))
 def test_cross_question_incompatible_raw_hint_refuses(self):
  paths=self.w['paths'];pair=None
  for x,y in combinations(QUESTIONS,2):
   for p in paths:
    for q in paths:
     if not any(z.val(x)==p.val(x) and z.val(y)==q.val(y) for z in paths):pair=(x,y,p.val(x),q.val(y));break
    if pair:break
   if pair:break
  self.assertIsNotNone(pair);x,y,v,w=pair
  c=dict(self.case);c['external']=dict(c['external']);c['external'][x,'a']=((v,),False);c['external'][x,'b']=((v,),False);c['external'][y,'c']=((w,),True)
  asked=((x,'a'),(x,'b'),(y,'c'))
  for a in asked:observe(self.w,c,'x',a)
  f=self.f(asked,case=c);self.assertEqual(f['status'],'cross_question_conflict');self.assertEqual(f['remaining'],0)
  self.assertEqual(direct_filter(paths,f['observations'],'strict')[1],'cross_question_conflict')
 def test_single_source_proposal_never_strict_admission(self):
  asked=tuple((q,'a') for q in QUESTIONS[:6])
  for a in asked:observe(self.w,self.case,'x',a)
  f=self.f(asked);self.assertEqual(f['remaining'],f['pre_count']);self.assertEqual(f['status'],'ambiguous_paths')
  single=self.f(asked,'single');self.assertLess(single['remaining'],f['remaining'])
if __name__=='__main__':unittest.main()
