import unittest
from source_position_teaching import train_gate,metrics
class Gate(unittest.TestCase):
 def test_only_train_same_tick_source_positive(self):
    def trace(src,tick,ids):return dict(source=src,physical_tick=tick,prefix=[],status='qualified_shadow',projected_votes={7:.4},projected_ancestry={7:ids})
    def mesh(src,tick,ids,weight=1):return dict(source=src,physical_tick=tick,cue_norm=weight,provenance=dict(mesh_source_episode_ids=ids))
    s=dict(position_trace=[trace('a',1,[1]),trace('b',2,[2]),trace('c',3,[3]),trace('held',1,[5]),trace('d',4,[4])],actual_mesh_recall_trace=[mesh('a',1,[1]),mesh('b',3,[2]),mesh('c',3,[99]),mesh('held',1,[5]),mesh('d',4,[4],0)])
    self.assertEqual(train_gate(s,('a','b','c','d')),dict(a=True,b=False,c=False,d=False))
    self.assertEqual(metrics({k:{'correct':k in ('a','d')}for k in 'abcd'},('a',),('b',),('c',),('d',)),dict(selected_train=1,selected_held=0,untouched_train=0,untouched_held=1))
