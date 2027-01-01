import unittest
from bench import lock,fresh_ops,raw_packet
from lineage import Capability,full_valid
from history import exact_sticky
from panel import create
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Revoke,Write
from experiments.knowledge_core_unification.hkb.body import _receipt
class AtomicTest(unittest.TestCase):
 def test_atomic_add_revoke(self):
  # Deterministic independent replica obtains actual source receipts; same exact
  # write/revoke transaction on primary restores active inventory in one CAS.
  a=create(67919,'unit');w=create(67919,'unit');b=w['interface'];ops=fresh_ops(w,'hidden_competitor');a['interface'].write(ops);pins=tuple(_receipt(p) for p,r in a['interface'].owner._active.values() if r.event.endswith('hidden_competitor'));self.assertEqual(len(pins),2);x=lock();c=Capability((('dev',b,w['registry']),),x['locked'],x['sha256']);base={n:dict(v) for n,v in c.refs.items()};starts={'dev':len(b.owner._journal)};st=b._state();delta=c.update('dev',ops+tuple(Revoke(p) for p in pins));self.assertEqual(st[1:],b._state()[1:]);self.assertEqual(b._state()[0]-st[0],4);self.assertEqual(full_valid(c.items,base),{'context':True,'role':True});self.assertEqual(exact_sticky(c.items,base,starts),{'context':False,'role':True});self.assertEqual(c.validity(),{'context':False,'role':True})
 def test_replay_plus_unrelated(self):
  w=create(67921,'unit');b=w['interface'];x=lock();c=Capability((('dev',b,w['registry']),),x['locked'],x['sha256']);base={n:dict(v) for n,v in c.refs.items()};starts={'dev':len(b.owner._journal)};r=next(r for r in w['rows'] if r['factor']=='context' and r['label'] is not None);p=r['supervision_pins'][0];st=b._state();delta=c.update('dev',(Write(raw_packet(b,p),p[1]),)+fresh_ops(w,'unrelated'));self.assertEqual(b._state()[0]-st[0],2);self.assertEqual(delta['relevant_count'],0);self.assertEqual(c.validity(),{'context':True,'role':True});self.assertEqual(c.validity(),exact_sticky(c.items,base,starts))
if __name__=='__main__':unittest.main()
