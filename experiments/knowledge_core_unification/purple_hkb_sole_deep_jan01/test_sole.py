import unittest
from sole_world import create
from sole_deep import SoleSurface,SoleSnapshot,SoleIndex,DecodeSession,terminal_batch
from experiments.knowledge_core_unification.purple_compact_sole_jan01.carrier import CompactM
from experiments.knowledge_core_unification.purple_compact_sole_jan01.gate import CompactGate
from experiments.knowledge_core_unification.purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.contract import encode,decode
from experiments.knowledge_core_unification.hkb.superposition import _probe
from snapshot_graph import reference,reconstruct
from deep import graph,dp,wire
from world import packet,EMPTY
from panel import PRED,TERM
from bench23 import aba
class Tests(unittest.TestCase):
 def make(self,seed,mode):
  w=create(seed,mode);b=w['body'];s=SoleSnapshot(b,w['scope'],True);f=SoleSnapshot(b,w['scope'],False);q=next(q for q in w['queries'] if q['depth']==8 and q['kind']=='unique' and q['contexts']==(w['contexts'][0],));self.assertEqual(s.proof_snapshot,f.proof_snapshot);return w,s,f,q
 def test_actual_sole_types_and_forged_decode(self):
  for mode in ('flat','compact','persistent'):
   w,s,f,q=self.make(74901,mode);b=w['body'];self.assertIs(type(b.gate),PersistentCompactGate if mode=='persistent' else CompactGate);self.assertIs(type(b.gate.issued.memory),CompactM);key=next(iter(s.cache_pins));sess=DecodeSession(b,s._slot_issue[0],s.slot_index);self.assertEqual(terminal_batch(b,key,sess),s.terminals[key]);
   with self.assertRaises(ValueError):terminal_batch(b,key,{})
   sess.entries={}
   with self.assertRaises(ValueError):terminal_batch(b,key,sess)
   full=SoleIndex(b,w['scope']);g=graph(full,q);r,c,_=dp(g);gg=s.query_graph(q);z,cc,_=dp(gg);self.assertEqual(r,z);self.assertEqual(wire(full,q,g,r,c),reconstruct(s.proof_snapshot,reference(s,q,gg,z,cc)))
 def test_cross_authority_ref_rejected(self):
  a,sa,fa,q=self.make(74911,'compact');b,sb,fb,qb=self.make(74911,'persistent');self.assertEqual(sa.state,sb.state);ga=sa.query_graph(q);ra,ca,_=dp(ga);gb=sb.query_graph(qb);rb,cb,_=dp(gb);self.assertEqual(ra,rb);self.assertEqual(wire(sa,q,ga,ra,ca),wire(sb,qb,gb,rb,cb));self.assertNotEqual(sa.snapshot_sha,sb.snapshot_sha);ref=reference(sa,q,ga,ra,ca)
  with self.assertRaises(ValueError):reconstruct(sb.proof_snapshot,ref)
 def test_pending_reissue_stock_and_persistent(self):
  for mode in ('compact','persistent'):
   w,s,f,q=self.make(74903,mode);b=w['body'];tag=w['scope'];ctx=w['contexts'][0];old=b.gate.issued;generous=b.gate.combined_budget;b.gate.combined_budget=b.gate.allocation()['combined'];ops=tuple(Write(packet(tag+'-pending',f'{tag}-pending-{g}',w['nodes'][0][0],PRED[0],w['nodes'][1][0],EMPTY,w['edgefield'],(tag+'-other',ctx,7)),None) for g in (0,1));d=s.update(ops);self.assertEqual(d['status'],'source_committed_memory_pending');self.assertFalse(old.current());self.assertIsNone(b._state()[1]);self.assertEqual(b.read(_probe((tag,ctx,7,TERM,'item',w['nodes'][8][0],'value')).wire()).geometry['status'],'pending_memory');
   with self.assertRaises(ValueError):s.query_graph(q)
   with self.assertRaises(ValueError):f.follow_current()
   s.resume(generous);f.follow_current();self.assertEqual(s.proof_snapshot,f.proof_snapshot);self.assertEqual(old.generation,b._state()[1])
 def test_persistent_missed_transition(self):
  w,s,f,q=self.make(74907,'persistent');b=w['body'];tag=w['scope'];ctx=w['contexts'][0]
  for i in range(2):
   ops=tuple(Write(packet(f'{tag}-skip-{i}',f'{tag}-skip-{i}-{g}',w['nodes'][0][0],PRED[0],w['nodes'][1][0],EMPTY,w['edgefield'],(tag+'-other',ctx,7)),None) for g in (0,1));b.write(ops)
  with self.assertRaises(ValueError):s.follow_current()
  new=SoleSnapshot(b,w['scope'],True);self.assertEqual(dp(new.query_graph(q))[0],dp(graph(SoleIndex(b,w['scope']),q))[0])
 def test_actual_persistent_aba_and_hidden_path(self):
  w,s,f,q=self.make(74909,'persistent');b=w['body'];before=b._state();ops=aba(w);d=s.update(ops);f.follow_current();self.assertEqual(before[1:],b._state()[1:]);self.assertEqual(b._state()[0]-before[0],4);self.assertEqual(s.proof_snapshot,f.proof_snapshot);ctx=w['contexts'][0];old=w['links'][0,0,0,0];alt=next(x for x in w['nodes'][1] if x!=old);tag=w['scope'];ops=tuple(Write(packet(tag+'-hidden',f'{tag}-hidden-{g}',w['nodes'][0][0],PRED[0],alt,EMPTY,w['edgefield'],(tag,ctx,7)),None) for g in (0,1));s.update(ops);f.follow_current();self.assertEqual(s.proof_snapshot,f.proof_snapshot);self.assertEqual(dp(s.query_graph(q))[0]['status'],'unresolved_refusal')
if __name__=='__main__':unittest.main()
