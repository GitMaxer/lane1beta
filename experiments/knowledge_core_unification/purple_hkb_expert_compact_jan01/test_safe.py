import unittest,json
from pathlib import Path
from safe import verify_world,verify_policy,safe_authorize,EXPECTED_POLICY,legacy_issue,lineage_records
from compact import CompactCapability,QueryDirectory,safe_query,safe_issue
from bench17 import lock,expand
from panel import create,SPLITS
from lineage import query,Capability
from history import exact_sticky
from world import packet,EMPTY
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.body import _receipt
from factor import sha
class ExplicitTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.w=create(68901,'unit')
 def test_valid(self):self.assertTrue(verify_world(self.w))
 def test_wrong_label_receipt(self):
  r=next(r for r in self.w['rows'] if r['label'] is not None);other=next(k for k in self.w['banks'][r['factor']] if k!=r['label']);i=self.w['rows'].index(r)
  for forged in (r|{'label':other},r|{'supervision_pins':r['pins']},r|{'pins':()},r|{'supervision':None}):
   rows=list(self.w['rows']);rows[i]=forged
   with self.assertRaises(ValueError):verify_world(self.w|{'rows':rows})
 def test_omitted_roster_and_marker(self):
  bank=self.w['banks'];subset=bank|{'context':dict(list(bank['context'].items())[:-1])}
  with self.assertRaises(ValueError):verify_world(self.w|{'banks':subset})
  with self.assertRaises(ValueError):verify_world(self.w|{'rows':self.w['rows'][1:]})
 def test_actual_hidden_training_descriptor(self):
  w=create(68917,'unit');b=w['interface'];reg=w['registry'];r=next(r for r in w['rows'] if r['factor']=='context' and r['label'] is not None);ident=r['key'][5];b.write(tuple(Write(packet(reg[0]+'-hidden-train',f'{reg[0]}-hidden-train-{g}',ident,'context-descriptor','descriptor-value',EMPTY,r['field'],reg),None) for g in (0,1)))
  with self.assertRaises(ValueError):verify_world(w)
 def test_forged_policy_rehash(self):
  x=lock();p=x['locked']|{'fit_seconds':1.};self.assertEqual(safe_authorize([],[],dict(locked=p,sha256=sha(p)))['status'],'unqualified_policy_or_source');cap,err=safe_issue([],[],dict(locked=p,sha256=sha(p)));self.assertIsNone(cap);self.assertEqual(err['status'],'unqualified_policy_or_source');self.assertEqual(legacy_issue([],[],(),(),p,self.w,self.w['rows'][0],sha(p))['status'],'unqualified_policy_or_source')
 def test_query_roster_omission(self):
  w=create(68903,'held');b=w['interface'];reg=w['registry'];d=QueryDirectory(b,reg,reg[0],7,('content','content2'));r=next(r for r in w['rows'] if r['factor']=='context' and r['kind']=='clean');p=lock()['locked'];v={'context':True,'role':True};a=d.query(r,p,v);self.assertEqual(sha(a),sha(query(b,reg,reg[0],7,('content','content2'),r,p,v)));d.rows={'context':{},'role':d.rows['role']}
  with self.assertRaises(ValueError):d.query(r,p,v)
 def test_query_external_advance(self):
  w=create(68907,'held');b=w['interface'];reg=w['registry'];d=QueryDirectory(b,reg,reg[0],7,('content','content2'));r=next(r for r in w['rows'] if r['factor']=='context' and r['kind']=='clean');ident=r['key'][5];b.write(tuple(Write(packet(reg[0]+'-ext',f'{reg[0]}-ext-{g}',ident,'context-descriptor','descriptor-value',EMPTY,r['field'],reg),None) for g in (0,1)))
  with self.assertRaises(ValueError):d.query(r,lock()['locked'],{'context':True,'role':True})
 def test_compact_atomic_aba_and_rollback(self):
  tr=[create(s,'train') for s in SPLITS['train']];ca=[create(s,'cal') for s in SPLITS['cal']];x=lock();compact=CompactCapability(tr,ca,x);old=Capability(compact.items,compact.policy,compact.pin);base={n:dict(v) for n,v in old.refs.items()};starts={n:len(body.owner._journal) for n,body,reg in old.items};w=tr[0];b=w['interface'];n=f'train-{w["seed"]}';reg=w['registry'];r=next(r for r in w['rows'] if r['factor']=='context' and r['label'] is not None);ident=r['key'][5];ops=tuple(Write(packet(reg[0]+'-atomic',f'{reg[0]}-atomic-{g}',ident,'context-descriptor','descriptor-value',EMPTY,r['field'],reg),None) for g in (0,1));replica=create(w['seed'],'train');replica['interface'].write(ops);pins=tuple(_receipt(p) for p,o in replica['interface'].owner._active.values() if o.event.endswith('-atomic'));self.assertEqual(len(pins),2);old_state=b._state();p=r['supervision_pins'][0];bad=tuple((*p[:1],p[1]+1,*p[2:]));
  with self.assertRaises(ValueError):compact.update(n,ops+(Revoke(bad),))
  self.assertEqual(old_state,b._state());self.assertEqual(compact.validity(),{'context':True,'role':True});d=compact.update(n,ops+tuple(Revoke(p) for p in pins));self.assertEqual(old_state[1:],b._state()[1:]);self.assertEqual(b._state()[0]-old_state[0],4);self.assertEqual(compact.validity(),{'context':False,'role':True});self.assertEqual(compact.validity(),exact_sticky(compact.items,base,starts));self.assertTrue(d['changes']);q=create(68909,'held');directory=QueryDirectory(q['interface'],q['registry'],q['registry'][0],7,('content','content2'));rr=next(r for r in q['rows'] if r['factor']=='context');self.assertEqual(safe_query(compact,directory,rr)['status'],'support_invalidated');compact.index={};self.assertEqual(safe_query(compact,directory,rr)['status'],'unqualified_policy_or_source')
if __name__=='__main__':unittest.main()
