"""Extra adversarial observations, independent actual source worlds."""
import unittest,json
from source31 import *
from path31 import *
from supplement31 import queries
from bench29 import theta
from carrier29 import CarrierAdapter
from experiments.knowledge_core_unification.hkb.contract import decode,encode
from experiments.knowledge_core_unification.hkb.body import _receipt
class Extra(unittest.TestCase):
 def make(self,seed,depth):
  SIZES[seed]=(256,depth);w=build(seed,'persistent');a=CarrierAdapter(w,theta());bp=BridgePublic(FactorPublic(a));return w,a,bp
 def change(self,w,bp,ops):
  self.assertEqual(w['body'].write(ops).status,'source_and_memory_current');before=len(w['body'].owner._journal);self.assertEqual(bp.sync_after_external()['status'],'current');self.assertEqual(len(w['body'].owner._journal),before)
 def test_actual_unique_explicit_context_revisit(self):
  w,a,bp=self.make(80317,5);q=queries(w)['context_return'];self.assertEqual(json.loads(bp.solve(q))['result']['status'],'unresolved_refusal');c0,c1,c2=w['axes'][0];node=w['xs'][w['s2']];self.change(w,bp,writes(w,'unique-return',c1,BRIDGE[1],c0,node,w['bf']['reverse']));r=json.loads(bp.solve(q));self.assertEqual((r['result']['status'],r['result']['count'],r['result']['endpoint'],r['result']['context']),('candidate_only',1,w['xs'][-1],c0));self.assertEqual(len(r['bridge_evidence']),2);self.assertFalse(r['cycles']);f=CarrierAdapter(w,theta());i=BridgeIndex(f);packed=(f.A[:,None,:]*f.O[None,:,:]).reshape(-1,f.access_width).astype(np.int8);g=graph_bridge(f,i,q,packed,Direct(f).route);self.assertEqual(frame_bridge(f,i,q,g,enum_strict(g)[0]),bp.solve(q));self.change(w,bp,revoke(w,'unique-return'));self.assertEqual(json.loads(bp.solve(q))['result']['status'],'unresolved_refusal')
 def test_actual_negative_source_polarity_conflict_veto(self):
  w,a,bp=self.make(80319,4);q=PathCue(panel(w)['switch01']);c0,c1,c2=w['axes'][0];x=w['xs'][w['s1']];raw=decode(packet('bridge-primary01','negative-independent-witness',c0,BRIDGE[0],c1,EMPTY,EMPTY,(w['tag'],x,1)));raw['present']=False
  self.change(w,bp,(Write(encode(raw),None),));r=json.loads(bp.solve(q));self.assertEqual(r['result']['status'],'unresolved_refusal');br=bp.index.records[bridge_key(w['tag'],x,BRIDGE[0],c0)];self.assertEqual(br.status,'unqualified');self.assertTrue(any(not x[-1] for x in br.raw));self.assertTrue(any(x[-1] for x in br.raw));self.assertTrue(any(x[2]=='unqualified_bridge' for x in r['unresolved']))
  rev=tuple(Revoke(_receipt(pin)) for pin,row in byevent(w,'bridge-primary01') if not row.present);self.assertEqual(len(rev),1);self.change(w,bp,rev);self.assertEqual(json.loads(bp.solve(q))['result']['status'],'candidate_only')
if __name__=='__main__':unittest.main()
