import unittest,json
import numpy as np
from experiments.knowledge_core_unification.hkb.lattice import Field
from snapshot import Sender,Receiver,check_snapshot,check_query,reconstruct,build_delta,apply_delta,pin_table_pack,pin_table_unpack,h,reference
from bench19 import lock,expand
from matrix import MatrixDirectory,safe_matrix
from compact import CompactCapability
from panel import create,SPLITS
from scaled_world import create as held_create
from world import packet,EMPTY
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.contract import encode,decode,LABELS
from experiments.knowledge_core_unification.hkb.body import _receipt
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  tr=[create(s,'train') for s in SPLITS['train']];ca=[create(s,'cal') for s in SPLITS['cal']];cls.cap=CompactCapability(tr,ca,lock());cls.train=tr
 def make(self,seed):
  w=held_create(seed,'held');b=w['interface'];reg=w['registry'];d=MatrixDirectory(b,reg,reg[0],7,('content','content2'));s=Sender(d,self.cap);r=Receiver(b,reg,reg[0],7,('content','content2'),self.cap,s.snapshot);q=next(x for x in w['rows'] if x['factor']=='context' and x['kind']=='clean');return w,d,s,r,q
 def test_exact_and_forged_ref(self):
  w,d,s,receiver,row=self.make(70901);ref=s.issue(row);v=receiver.receive(ref,row);full=encode(safe_matrix(self.cap,d,row,'sort')[0]);self.assertEqual(v.wire(),full);self.assertEqual(reconstruct(ref,s.snapshot,row),full);pin=pin_table_pack([full,full]);self.assertEqual(pin_table_unpack(pin),[full,full]);self.assertFalse(v.source_authority);self.assertFalse(v.execution_permitted)
  for mutation in ('winner','proof_count','request','snapshot'):
   x=check_query(ref)
   if mutation=='winner':x['frame']['winner']='forged-identity'
   elif mutation=='proof_count':x['proof_count']=0;x['has_roster']=False
   elif mutation=='request':x['request_sha']='0'*64
   else:x['snapshot_sha']='1'*64
   with self.assertRaises(ValueError):receiver.receive(encode(x),row)
 def test_omitted_duplicate_wrong_policy(self):
  w,d,s,receiver,row=self.make(70903);b=w['interface'];reg=w['registry'];x=check_snapshot(s.snapshot);x['records']['context'].pop();x['roster_sha']='0'*64;fake=encode(x);check_snapshot(fake)
  with self.assertRaises(ValueError):Receiver(b,reg,reg[0],7,('content','content2'),self.cap,fake)
  x=check_snapshot(s.snapshot);x['records']['context'].append(x['records']['context'][-1]);
  with self.assertRaises(ValueError):check_snapshot(encode(x))
  x=check_snapshot(s.snapshot);x['policy_sha']='1'*64
  with self.assertRaises(ValueError):check_snapshot(encode(x))
 def test_same_m_epoch_delta_and_hidden_omission(self):
  w,d,s,receiver,row=self.make(70907);b=w['interface'];reg=w['registry'];old=s.snapshot;ref=s.issue(row);before=b._state();v=w['banks']['context'][row['label']][0];ident=f'{reg[0]}-input-1100';ops=tuple(Write(packet(reg[0]+'-dup',f'{reg[0]}-dup-{g}',ident,'context-descriptor','descriptor-value',EMPTY,v,reg),None) for g in (0,1));d.update(ops);self.assertEqual(before[1:],b._state()[1:]);self.assertNotEqual(before[0],b._state()[0]);new=Sender(d,self.cap);self.assertEqual(new.issue(row),new.issue(row));
  with self.assertRaises(ValueError):receiver.receive(ref,row)
  # Structurally well-formed self-hashed target omission, no live authority.
  x=check_snapshot(new.snapshot);x['records']['context']=[r for r in x['records']['context'] if r[0]!=ident];x['roster_sha']='2'*64;fake=encode(x);bad=build_delta(old,fake);self.assertEqual(apply_delta(old,bad),fake)
  with self.assertRaises(ValueError):receiver.delta(bad)
  good=build_delta(old,new.snapshot);receiver.delta(good);v=receiver.receive(new.issue(row),row);self.assertIsNone(v.result['winner']);
  with self.assertRaises(ValueError):receiver.delta(good)
  with self.assertRaises(ValueError):receiver.receive(ref,row)
 def test_atomic_aba_delta(self):
  w,d,s,receiver,row=self.make(70909);b=w['interface'];reg=w['registry'];old=s.snapshot;ref=s.issue(row);v=w['banks']['context'][row['label']][0];ident=f'{reg[0]}-input-1100';ops=tuple(Write(packet(reg[0]+'-aba',f'{reg[0]}-aba-{g}',ident,'context-descriptor','descriptor-value',EMPTY,v,reg),None) for g in (0,1));replica=held_create(w['seed'],'held');replica['interface'].write(ops);pins=tuple(_receipt(p) for p,o in replica['interface'].owner._active.values() if o.event.endswith('-aba'));self.assertEqual(len(pins),2);before=b._state();d.update(ops+tuple(Revoke(p) for p in pins));self.assertEqual(before[1:],b._state()[1:]);self.assertEqual(b._state()[0]-before[0],4);new=Sender(d,self.cap);delta=build_delta(old,new.snapshot);obj=decode(delta,limit=4<<20);self.assertTrue(all(not v['upsert'] and not v['remove'] for v in obj['changes'].values()));receiver.delta(delta);self.assertEqual(receiver.receive(new.issue(row),row).wire(),full:=encode(safe_matrix(self.cap,d,row,'sort')[0]));self.assertEqual(reconstruct(new.issue(row),new.snapshot,row),full)
  with self.assertRaises(ValueError):receiver.receive(ref,row)
 def test_bounded_delta_reissue(self):
  w,d,s,receiver,row=self.make(70911);expand(w,d,4,128);new=Sender(d,self.cap)
  with self.assertRaises(ValueError):build_delta(s.snapshot,new.snapshot)
  receiver.replace(new.snapshot);self.assertEqual(receiver.receive(new.issue(row),row).wire(),encode(safe_matrix(self.cap,d,row,'sort')[0]))
 def test_partial_prefix_and_near_duplicate(self):
  w,d,s,receiver,row=self.make(70915);b=w['interface'];reg=w['registry'];orig,pins=w['banks']['context'][row['label']];rows=[]
  for i,l,weights in orig.rows:
   q=np.asarray(weights).copy();hi=int(np.argmax(q));lo=int(np.argmin(q));delta=min(1e-12,q[hi]/2);q[hi]-=delta;q[lo]+=delta;rows.append((i,l,tuple(map(float,q))))
  near=Field(tuple(rows));ident=f'{reg[0]}-input-1100';ops=tuple(Write(packet(reg[0]+'-near',f'{reg[0]}-near-{g}',ident,'context-descriptor','descriptor-value',EMPTY,near,reg),None) for g in (0,1));d.update(ops);new=Sender(d,self.cap);receiver.delta(build_delta(s.snapshot,new.snapshot));block=d.blocks['context'];self.assertNotEqual(block.proofs[block.ids.index(ident)][3],block.proofs[block.ids.index(row['label'])][3]);ref=new.issue(row);v=receiver.receive(ref,row);self.assertIsNone(v.result['winner']);self.assertEqual(reconstruct(ref,new.snapshot,row),v.wire());
  revisions=[]
  for pin in pins:
   obj=next(decode(raw) for op,raw in reversed(b.owner._journal) if op=='write' and decode(raw)['source']==pin[0]);obj['revision']=1;obj['after']={LABELS[i]:list(v) for i,l,v in orig.rows[:2]};obj['after_levels']={LABELS[i]:l for i,l,v in orig.rows[:2]};revisions.append(Write(encode(obj),0))
  d.update(tuple(revisions));partial=Sender(d,self.cap);receiver.delta(build_delta(new.snapshot,partial.snapshot));ref=partial.issue(row);v=receiver.receive(ref,row);self.assertEqual(v.result['status'],'unbounded_descriptor_competitor');self.assertFalse(check_query(ref)['has_roster']);self.assertEqual(reconstruct(ref,partial.snapshot,row),v.wire())
 def test_pin_table_duplicate(self):
  w,d,s,receiver,row=self.make(70913);raw=receiver.receive(s.issue(row),row).wire();p=decode(pin_table_pack([raw]),limit=4<<20);p['pin_table'].append(p['pin_table'][0]);
  with self.assertRaises(ValueError):pin_table_unpack(encode(p))
  with self.assertRaises(ValueError):pin_table_pack([raw]*65)
 def test_training_lineage_change_requires_reissue(self):
  w,d,s,receiver,row=self.make(70917);before=w['interface']._state();old_ref=s.issue(row);tw=self.train[0];tag=tw['registry'][0];r=next(r for r in tw['rows'] if r['factor']=='context' and r['label'] is not None);ops=tuple(Write(packet(tag+'-scope-change',f'{tag}-scope-change-{g}',r['key'][5],'context-input','descriptor-value',EMPTY,r['field'],(tag,'unrelated',0)),None) for g in (0,1));self.cap.update(f'train-{tw["seed"]}',ops);self.assertEqual(w['interface']._state(),before);self.assertEqual(self.cap.validity(),{'context':True,'role':True});
  with self.assertRaises(ValueError):receiver.receive(old_ref,row)
  with self.assertRaises(ValueError):s.issue(row)
  new=Sender(d,self.cap);self.assertNotEqual(check_snapshot(s.snapshot)['lineage_sha'],check_snapshot(new.snapshot)['lineage_sha']);self.assertEqual(check_snapshot(s.snapshot)['state'],check_snapshot(new.snapshot)['state']);
  with self.assertRaises(ValueError):build_delta(s.snapshot,new.snapshot)
  receiver.replace(new.snapshot);self.assertEqual(receiver.receive(new.issue(row),row).wire(),encode(safe_matrix(self.cap,d,row,'sort')[0]));old_ref=new.issue(row);self.cap.update(f'train-{tw["seed"]}',(Revoke(r['supervision_pins'][0]),));self.assertFalse(self.cap.validity()['context']);
  with self.assertRaises(ValueError):receiver.receive(old_ref,row)
  newest=Sender(d,self.cap);receiver.replace(newest.snapshot);self.assertEqual(receiver.receive(newest.issue(row),row).result['status'],'support_invalidated')
if __name__=='__main__':unittest.main()
