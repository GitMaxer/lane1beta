import unittest,json
from bench import lock,fresh_ops,revise
from lineage import Capability,inventory,full_valid,query
from history import exact_sticky,verify_direct_inventory
from panel import create
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Revoke
from experiments.knowledge_core_unification.hkb.body import _receipt
from factor import sha
class Tests(unittest.TestCase):
 def make(self,seed):
  w=create(seed,'unit');x=lock();cap=Capability((('dev',w['interface'],w['registry']),),x['locked'],x['sha256']);base={n:dict(v) for n,v in cap.refs.items()};start={'dev':len(w['interface'].owner._journal)};return w,cap,base,start
 def test_transient_hidden_competitor_aba(self):
  w,c,base,starts=self.make(67901);b=w['interface'];st=b._state();self.assertEqual(verify_direct_inventory(b,w['registry']),len(base['dev']));d=c.update('dev',fresh_ops(w,'hidden_competitor'));self.assertFalse(c.validity()['context']);self.assertTrue(c.validity()['role']);pins=tuple(_receipt(pin) for pin,row in b.owner._active.values() if row.event.endswith('hidden_competitor'));self.assertEqual(len(pins),2);c.update('dev',tuple(Revoke(p) for p in pins));self.assertEqual(st[1:],b._state()[1:]);self.assertNotEqual(st[0],b._state()[0]);self.assertEqual(full_valid(c.items,base),{'context':True,'role':True});self.assertEqual(exact_sticky(c.items,base,starts),c.validity());self.assertEqual(c.validity(),{'context':False,'role':True})
 def test_external_gate_change_refusal(self):
  w,c,base,starts=self.make(67903);w['interface'].write(fresh_ops(w,'unrelated'))
  with self.assertRaises(ValueError):c.validity()
 def test_forged_policy_pin(self):
  w=create(67907,'unit');x=lock();bad=x['locked']|{'fit_seconds':1.}
  with self.assertRaises(ValueError):Capability((('dev',w['interface'],w['registry']),),bad,x['sha256'])
 def test_rollback_and_unrelated(self):
  w,c,base,starts=self.make(67909);b=w['interface'];before=b._state();c.update('dev',fresh_ops(w,'unrelated'));self.assertEqual(c.validity(),{'context':True,'role':True});self.assertEqual(exact_sticky(c.items,base,starts),c.validity());self.assertEqual(before[1:],b._state()[1:]);self.assertNotEqual(before[0],b._state()[0]);r=next(r for r in w['rows'] if r['label'] is not None);p=r['supervision_pins'][0];bad=tuple((*p[:1],p[1]+1,*p[2:]));before=b._state()
  with self.assertRaises(ValueError):c.update('dev',fresh_ops(w,'rollback')+(Revoke(bad),))
  self.assertEqual(before,b._state());self.assertEqual(exact_sticky(c.items,base,starts),c.validity())
if __name__=='__main__':unittest.main()
