import unittest,json
from dataclasses import replace
from source35 import build,WORLDS
from source32 import live,pairkeys,KnowledgeBody,Write,Revoke,packet,BRIDGE
from bench35 import Run
from controller38 import ExternalController
from request38 import Broker,Request
from pair34 import fresh_fit,fresh_pair_cal
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.hkb.contract import decode,encode
from bench29 import reachable_numeric
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.cap,_=fresh_fit();cls.cal,_=fresh_pair_cal(cls.cap)
 def make(self,seed):
  WORLDS[seed]=(256,4,'persistent',0,'all');w,o=build(seed);r=Run(w,o,self.cap,self.cal);return w,o,r,ExternalController(r)
 def find(self,w,o,r,c):
  for row in w['panel']:
   cue=r.cue(row);p,g,ans,pre,old=r.check(cue)
   if p['status']=='current' and g['compatible'] and ans['preferred'] is None:
    offer=o.offer(row['event']);item,d,resources=c.issue(cue,offer,5,True)
    if d['status']=='external_measurement_candidate_only' and d.get('minimum_set'):return row,cue,offer,item,d,resources
  self.fail('fresh actual development fixture has no qualified structural request')
 def test_actual_detached_receipt_shape_foreign_and_single_writer(self):
  w,o,r,c=self.make(81101);row,cue,offer,item,d,res=self.find(w,o,r,c);body=w['body'];old=body._state();n=len(body.owner._journal);self.assertFalse(d['source_authority']);self.assertFalse(d['execution_permitted']);self.assertIsNone(d['blue']['weights']);self.assertIsNone(d['yellow']['logit']);self.assertFalse(hasattr(c.broker,'write'));self.assertEqual(reachable_numeric((r.a.body.gate,r.a.m)),{'raw':0,'compact':1});self.assertTrue(c.receiver.verify(item.wire,cue,offer,5,batch=True));self.assertFalse(c.receiver.verify(item.wire,cue,replace(offer),5,batch=True));bad=json.loads(item.wire);bad['selected']=[];self.assertFalse(c.receiver.verify(encode(bad),cue,offer,5,batch=True));self.assertFalse(c.broker.verify(item.wire,cue,offer,4,batch=True));
  acts=tuple(tuple(a) for a in d['selected']);ops,ev=o.request(offer,acts,5);self.assertEqual(c.broker.validate_receipts(item,ops)['status'],'receipt_shape_current');self.assertEqual(c.broker.validate_receipts(item,(ops[0],ops[0]))['status'],'receipt_shape_refused');self.assertEqual(c.broker.validate_receipts(item,(Write(ops[0].packet,ops[0].expected_prior+1),ops[1]))['status'],'receipt_shape_refused');self.assertEqual(c.broker.validate_receipts(replace(item),ops)['status'],'receipt_shape_refused');raw=decode(ops[0].packet);key=next(iter(raw['before']));raw['before'][key]=[1/3,1/3,1/3];self.assertEqual(c.broker.validate_receipts(item,(Write(encode(raw),ops[0].expected_prior),ops[1]))['status'],'receipt_shape_refused');self.assertEqual(body._state(),old);self.assertEqual(len(body.owner._journal),n);change=body.write(ops);self.assertEqual(change.status,'source_and_memory_current');self.assertEqual(len(body.owner._journal),n+2);self.assertFalse(r.bp.sync_after_external()['source_replayed']);r.view.rebind();self.assertEqual(c.broker.validate_receipts(item,ops)['status'],'receipt_shape_refused');self.assertFalse(c.broker.verify(item.wire,cue,offer,5,batch=True))
  w2,o2,r2,c2=self.make(81102);self.assertFalse(c2.broker.verify(item.wire,cue,offer,5,batch=True))
 def test_actual_same_M_ABA_and_revoke(self):
  w,o,r,c=self.make(81103);row,cue,offer,item,d,res=self.find(w,o,r,c);body=w['body'];old=body._state();c0,c1=w['axes'][0][:2];node=w['xs'][w['s1']];pair,_,_,_,_=r.check(cue);field=pair['measurement'].before;tmp=KnowledgeBody.loads(body.owner.dumps());op=Write(packet('temporary-measure-aba','measurement-aba-group',c0,BRIDGE[0],c1,field,field,(w['tag']+'-outside',node,1)),None);pin=tmp.write(op.packet,expected_prior=None).receipt;del tmp
  self.assertEqual(body.write((op,Revoke(pin))).status,'source_and_memory_current');now=body._state();self.assertEqual(old[1:],now[1:]);self.assertGreater(now[0],old[0]);self.assertFalse(c.broker.verify(item.wire,cue,offer,5,batch=True));self.assertFalse(r.bp.sync_after_external()['source_replayed']);r.view.rebind();self.assertFalse(c.broker.verify(item.wire,cue,offer,5,batch=True));fresh=o.offer(row['event']);fresh_item,fd,fr=c.issue(cue,fresh,5,True);self.assertEqual(fd['status'],'external_measurement_candidate_only');pin,_=live(w,row['event'])[0];self.assertEqual(body.write((Revoke(_receipt(pin)),)).status,'source_and_memory_current');self.assertFalse(r.bp.sync_after_external()['source_replayed']);r.view.rebind();self.assertFalse(c.broker.verify(fresh_item.wire,cue,fresh,5,batch=True));f=json.loads(c.broker.issue(cue,None,5,batch=True).wire);self.assertEqual(f['status'],'measurement_unqualified_source_pair');self.assertEqual(f['selected'],[])
 def test_actual_pending_cap_and_external_reissue(self):
  w,o,r,c=self.make(81104);row,cue,offer,item,d,res=self.find(w,o,r,c);gate=w['body'].gate;generous=gate.combined_budget;n0=len(w['body'].owner._journal);e0=w['body']._state()[0];gate.combined_budget=1;delta=c.apply(item,d,res,cue);self.assertEqual(delta['status'],'pending_memory');self.assertFalse(c.broker.verify(item.wire,cue,offer,5,batch=True));self.assertEqual(json.loads(c.broker.issue(cue,None,5,batch=True).wire)['status'],'pending_memory');c.resume(generous);self.assertFalse(c.broker.verify(item.wire,cue,offer,5,batch=True));p,g,ans,now,wire=r.check(cue);self.assertEqual(p['status'],'current');self.assertEqual(len(w['body'].owner._journal),n0+2);self.assertEqual(w['body']._state()[0],e0+2);self.assertEqual(reachable_numeric((r.a.body.gate,r.a.m)),{'raw':0,'compact':1})
if __name__=='__main__':unittest.main()
