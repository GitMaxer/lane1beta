import unittest
from dataclasses import replace
from .test_ranked_transition_discovery import data
from .ranked_transition_discovery import RankedTransitionDiscovery
from .channel_composition_guard import ChannelCompositionGuard
class TestChannelCompositionGuard(unittest.TestCase):
    def test_guard_lifecycle(self):
        f=data(23,13,'f');c=data(24,13,'c');o=RankedTransitionDiscovery(f,c,seed=402,repetitions=127);r=o.read(expected_lease=o.pin());l=ChannelCompositionGuard(o,r,f,c,7,expected_graph=o.pin(),seed=402)
        h=data(25,13,'h',n=3);by={p.action:p for p in h if p.group=='h:0'};q=l.needs_query(expected_lease=l.pin());rows=[by[a]for a in q];receipt=l.predict('h:0',rows,expected_lease=l.pin());self.assertTrue(l.verify(receipt,rows,expected_lease=l.pin()));self.assertFalse(l.verify(replace(receipt,execution_permitted=0),rows,expected_lease=l.pin()))
        with self.assertRaises(ValueError):l.predict('c:0',rows,expected_lease=l.pin())
        if q:
            bad=[replace(rows[0],content=c[0].content),rows[1]]
            with self.assertRaises(ValueError):l.predict('h:0',bad,expected_lease=l.pin())
        o.withdraw(f[0].source,expected_lease=o.pin(),expected_source=f[0].pin());self.assertFalse(l.verify(receipt,rows,expected_lease=l.pin()))
