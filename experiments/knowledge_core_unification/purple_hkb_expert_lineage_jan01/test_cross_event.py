import unittest
from bench import lock,raw_packet
from lineage import Capability,full_valid
from history import exact_sticky
from panel import create
from world import packet,EMPTY
from experiments.knowledge_core_unification.hkb.contract import decode
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write
class EventTest(unittest.TestCase):
 def test_cross_chart_event_closure(self):
  w=create(67913,'unit');b=w['interface'];reg=w['registry'];x=lock();c=Capability((('dev',b,reg),),x['locked'],x['sha256']);base={n:dict(v) for n,v in c.refs.items()};starts={'dev':len(b.owner._journal)};r=next(r for r in w['rows'] if r['factor']=='context' and r['label'] is not None);obj=decode(raw_packet(b,r['pins'][0]));old=b._state();ops=(Write(packet(obj['event'],f'{reg[0]}-cross-chart-witness',r['key'][5],'context-input','descriptor-value',EMPTY,r['field'],(reg[0],'different-chart',0)),None),);delta=c.update('dev',ops);self.assertEqual(old[1:],b._state()[1:]);self.assertGreater(delta['relevant_count'],0);self.assertFalse(c.validity()['context']);self.assertTrue(c.validity()['role']);self.assertEqual(c.validity(),exact_sticky(c.items,base,starts))
if __name__=='__main__':unittest.main()
