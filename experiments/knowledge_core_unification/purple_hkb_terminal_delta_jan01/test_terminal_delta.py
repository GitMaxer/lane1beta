import unittest
from dataclasses import replace
from large_world import create
from terminal_delta import TerminalDelta,can_reuse,Provenance,inventory,PageDecodeSession,current_terminal_record
from snapshot_graph import GraphSnapshot,Receiver,reference,reconstruct
from deep import dp,wire
from panel import TERM
from world import packet,EMPTY,random_field
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.contract import encode,decode,LABELS
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.body import _receipt
import numpy as np
class Tests(unittest.TestCase):
 def make(self,seed):
  w=create(seed);b=w['body'];new=TerminalDelta(b,w['scope']);old=GraphSnapshot(b,w['scope']);return w,new,old
 def test_forged_cache_and_page_identity(self):
  w,n,o=self.make(73901);k=next(k for k in n.cache_pins);cached=n.terminals[k];slot=n.slot_index[k];pin=n.cache_pins[k];self.assertTrue(can_reuse(k,cached,slot,slot,set(),pin));flat,geom,proof=cached;rows=[]
  for i,l,weights in geom.rows:
   q=np.asarray(weights).copy();hi=int(np.argmax(q));lo=int(np.argmin(q));delta=min(.02,q[hi]/2);q[hi]-=delta;q[lo]+=delta;rows.append((i,l,tuple(map(float,q))))
  forged=(flat,Field(tuple(rows)),proof);self.assertEqual(forged[1].mask,geom.mask);self.assertFalse(can_reuse(k,forged,slot,slot,set(),pin)); clone=replace(slot.page);self.assertIsNot(clone,slot.page);self.assertFalse(can_reuse(k,cached,slot,Provenance(clone,slot.page_pin,slot.slot),set(),pin));self.assertFalse(can_reuse(k,cached,slot,slot,{k[:-1]},pin));session=PageDecodeSession(w['body'],n._slot_issue[0],n.slot_index);self.assertEqual(current_terminal_record(w['body'],k,session),cached);
  with self.assertRaises(ValueError):current_terminal_record(w['body'],k,{id(slot.page):{k:forged[1]}})
  session.entries={}
  with self.assertRaises(ValueError):current_terminal_record(w['body'],k,session)
  n.cache_pins={}
  with self.assertRaises(ValueError):n.current()
 def test_actual_local_revision(self):
  w,n,o=self.make(73903);b=w['body'];p=w['termpins'][0,8,0];v=random_field(np.random.default_rng(42));ops=[]
  for pin in p:
   obj=next(decode(raw) for op,raw in reversed(b.owner._journal) if op=='write' and decode(raw)['source']==pin[0]);obj['revision']=1;obj['after']={LABELS[i]:list(v) for i,l,v in v.rows};obj['after_levels']={LABELS[i]:l for i,l,v in v.rows};ops.append(Write(encode(obj),0))
  q=next(q for q in w['queries'] if q['depth']==8 and q['kind']=='unique');g=n.query_graph(q);r,c,_=dp(g);oldref=reference(n,q,g,r,c);receiver=Receiver(b,w['scope'],n.proof_snapshot);self.assertEqual(receiver.verify(q,oldref),r);oldstate=n.state;oldraw=n.proof_snapshot;d=n.update(tuple(ops));f=o.follow_current();self.assertTrue(d['geometry_changed']);self.assertGreater(d['reused_terminals'],0);self.assertLess(d['refresh_terminals'],f['refresh_terminals']);self.assertEqual(n.proof_snapshot,o.proof_snapshot);self.assertNotEqual(oldstate,n.state);self.assertNotEqual(oldraw,n.proof_snapshot);fresh=GraphSnapshot(b,w['scope']);self.assertEqual(n.proof_snapshot,fresh.proof_snapshot);
  with self.assertRaises(ValueError):receiver.verify(q,oldref)
  receiver.advance(n.proof_snapshot);gg=n.query_graph(q);z,cc,_=dp(gg);self.assertEqual(receiver.verify(q,reference(n,q,gg,z,cc)),z)
 def test_actual_terminal_weak_and_conflict(self):
  w,n,o=self.make(73907);b=w['body'];q=next(q for q in w['queries'] if q['depth']==8 and q['kind']=='unique' and q['contexts']==(w['contexts'][0],));node=q['start']
  for l in range(8):j=w['nodes'][l].index(node);node=w['links'][0,l,j,0]
  j=w['nodes'][8].index(node);pins=w['termpins'][0,8,j];d=n.update((Revoke(pins[0]),));o.follow_current();self.assertEqual(n.proof_snapshot,o.proof_snapshot);g=n.query_graph(q);r,c,_=dp(g);self.assertEqual(r['status'],'unresolved_refusal');self.assertIsNone(r['path']);key=(w['scope'],w['contexts'][0],7,TERM,'item',node,'value');self.assertNotIn(key,n.cache_pins)
  tag=w['scope'];target=next(x for x in w['targets'][8] if x!=w['targets'][8][j]);ops=tuple(Write(packet(tag+'-weak-alt',f'{tag}-weak-alt-{g}',node,TERM,target,EMPTY,w['fields'][0,8,j],(tag,w['contexts'][0],7)),None) for g in (0,1));n.update(ops);o.follow_current();self.assertEqual(n.proof_snapshot,o.proof_snapshot)
 def test_actual_terminal_same_cas_aba(self):
  w,n,o=self.make(73909);b=w['body'];tag=w['scope'];ctx=w['contexts'][0];node=w['nodes'][8][0];target=w['targets'][8][1];v=w['fields'][0,8,0];ops=tuple(Write(packet(tag+'-term-aba',f'{tag}-term-aba-{g}',node,TERM,target,EMPTY,v,(tag,ctx,7)),None) for g in (0,1));replica=create(w['seed']);replica['body'].write(ops);pins=tuple(_receipt(p) for p,r in replica['body'].owner._active.values() if r.event.endswith('-term-aba'));self.assertEqual(len(pins),2);before=b._state();d=n.update(ops+tuple(Revoke(p) for p in pins));f=o.follow_current();self.assertEqual(before[1:],b._state()[1:]);self.assertEqual(b._state()[0]-before[0],4);self.assertEqual(d['refresh_terminals'],1);self.assertEqual(n.proof_snapshot,o.proof_snapshot);self.assertEqual(d['refresh_terminals'],f['refresh_terminals'])
if __name__=='__main__':unittest.main()
