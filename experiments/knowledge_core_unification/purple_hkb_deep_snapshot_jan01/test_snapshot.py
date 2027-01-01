import unittest,json
from variant_world import create
from snapshot_graph import GraphSnapshot,Receiver,reference,reconstruct,history_check,MAX_SNAP
from deep import Index,graph,dp,wire,verify
from panel import PRED,TERM
from world import packet,EMPTY,random_field
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.contract import encode,decode,LABELS
from experiments.knowledge_core_unification.hkb.body import _receipt
import numpy as np
class Tests(unittest.TestCase):
 def make(self,seed):
  w=create(seed);b=w['body'];s=GraphSnapshot(b,w['scope']);r=Receiver(b,w['scope'],s.proof_snapshot);q=next(q for q in w['queries'] if q['depth']==8 and q['kind']=='unique' and q['contexts']==(w['contexts'][0],));return w,s,r,q
 def ref(self,s,q):
  g=s.query_graph(q);r,c,_=dp(g);raw=wire(s,q,g,r,c);ref=reference(s,q,g,r,c);self.assertEqual(reconstruct(s.proof_snapshot,ref),raw);return ref,r
 def test_forged_snapshot_and_reference(self):
  w,s,receiver,q=self.make(72901);ref,r=self.ref(s,q);self.assertEqual(receiver.verify(q,ref),r);x=decode(ref,limit=2<<20);x['frame']['result']['count']=99
  with self.assertRaises(ValueError):receiver.verify(q,encode(x))
  x=decode(s.proof_snapshot,limit=MAX_SNAP);x['proofs'].pop();
  with self.assertRaises(ValueError):Receiver(w['body'],w['scope'],encode(x))
  with self.assertRaises(TypeError):s.proofs[0]['status']='forged'
 def test_acknowledgement_unrelated_scope(self):
  w,s,receiver,q=self.make(72903);old,r=self.ref(s,q);tag=w['scope'];ctx=w['contexts'][0];ops=tuple(Write(packet(tag+'-unrelated',f'{tag}-unrelated-{g}',w['nodes'][0][0],PRED[0],w['nodes'][1][0],EMPTY,w['edgefield'],(tag+'-other',ctx,7)),None) for g in (0,1));d=s.update(ops);self.assertEqual(d['affected'],0);self.assertEqual(d['before'][1:],d['after'][1:]);self.assertEqual(d['refresh_edges'],0);new,z=self.ref(s,q)
  with self.assertRaises(ValueError):receiver.verify(q,old)
  forged=decode(s.proof_snapshot,limit=MAX_SNAP);forged['proofs'].pop()
  with self.assertRaises(ValueError):receiver.advance(encode(forged))
  with self.assertRaises(ValueError):receiver.verify(q,new)
  receiver.advance(s.proof_snapshot);self.assertEqual(receiver.verify(q,new),z)
 def test_same_cas_aba(self):
  w,s,receiver,q=self.make(72907);b=w['body'];tag=w['scope'];loc=(tag,w['contexts'][0],7);old,r=self.ref(s,q);oldh=history_check(b,tag);ops=tuple(Write(packet(tag+'-atomic',f'{tag}-atomic-{g}',w['nodes'][0][0],PRED[3],w['nodes'][1][0],EMPTY,w['edgefield'],loc),None) for g in (0,1));replica=create(w['seed']);replica['body'].write(ops);pins=tuple(_receipt(p) for p,r in replica['body'].owner._active.values() if r.event.endswith('-atomic'));self.assertEqual(len(pins),2);before=b._state();d=s.update(ops+tuple(Revoke(p) for p in pins));self.assertEqual(before[1:],b._state()[1:]);self.assertEqual(b._state()[0]-before[0],4);self.assertGreater(d['affected'],0);self.assertNotEqual(oldh['journal_sha'],history_check(b,tag)['journal_sha']);receiver.advance(s.proof_snapshot);new,z=self.ref(s,q);self.assertEqual(z,r);self.assertEqual(receiver.verify(q,new),z)
  with self.assertRaises(ValueError):receiver.verify(q,old)
 def test_terminal_geometry_refresh(self):
  w,s,receiver,q=self.make(72909);b=w['body'];p=w['termpins'][1,8,2];v=random_field(np.random.default_rng(42));ops=[]
  for pin in p:
   obj=next(decode(raw) for op,raw in reversed(b.owner._journal) if op=='write' and decode(raw)['source']==pin[0]);obj['revision']=1;obj['after']={LABELS[i]:list(v) for i,l,v in v.rows};obj['after_levels']={LABELS[i]:l for i,l,v in v.rows};ops.append(Write(encode(obj),0))
  d=s.update(tuple(ops));self.assertTrue(d['geometry_changed']);self.assertEqual(d['refresh_edges'],0);self.assertEqual(d['refresh_terminals'],36);follow=receiver.advance(s.proof_snapshot);self.assertEqual(follow['refresh_terminals'],36);ref,r=self.ref(s,q);self.assertEqual(receiver.verify(q,ref),r);self.assertEqual(verify(b,w['scope'],q,reconstruct(s.proof_snapshot,ref)),r)
 def test_actual_weak_terminal_competitor(self):
  w,s,receiver,q=self.make(72911);b=w['body'];tag=w['scope'];ctx=w['contexts'][0];node=q['start']
  for l in range(8):j=w['nodes'][l].index(node);node=w['links'][0,l,j,0]
  j=w['nodes'][8].index(node);dest=next(v for v in w['targets'][8] if v!=w['targets'][8][j]);ops=(Write(packet(tag+'-weak-term',tag+'-weak-term-witness',node,TERM,dest,EMPTY,w['fields'][0,8,j],(tag,ctx,7)),None),);s.update(ops);receiver.advance(s.proof_snapshot);ref,r=self.ref(s,q);self.assertEqual(r['status'],'unresolved_refusal');self.assertIsNone(r['path']);self.assertEqual(receiver.verify(q,ref),r)
if __name__=='__main__':unittest.main()
