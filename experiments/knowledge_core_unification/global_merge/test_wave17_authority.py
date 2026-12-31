"""Candidate-only result containers cannot serialize a forged execution grant."""
import unittest
from dataclasses import replace
from ..hkb.contract import encode,decode
from ..hkb.content_search import Search
from ..hkb.transport_world import World
from .experience_core import CandidateFrame
from .unified_read import UnifiedFrame

class Authority(unittest.TestCase):
    def test_candidate_flags(self):
        s=Search('candidate_only','m','cue')
        nav=encode({'execution_permitted':False})
        c=CandidateFrame('g','a',nav,'candidate_only',s)
        u=UnifiedFrame('q','a','m','t','candidate',nav,nav)
        for x in (s,c,u):
            self.assertFalse(x.execution_permitted)
            with self.assertRaises(ValueError):replace(x,execution_permitted=True)
        self.assertFalse(decode(c.wire())['search']['execution_permitted'])
        self.assertFalse(decode(u.wire())['trajectory']['execution_permitted'])
        bad=encode({'nested':{'execution_permitted':True}})
        for kw in ({'navigation':bad},{'trajectory':bad}):
            with self.assertRaises(ValueError):replace(u,**kw).wire()
        with self.assertRaises(ValueError):replace(c,navigation=bad).wire()
        # Arbitrary Python reflection is not an authenticity model; the wire still refuses.
        object.__setattr__(s,'execution_permitted',True)
        with self.assertRaises(ValueError):c.wire()

    def test_trajectory_flag(self):
        # Direct constructor allows no execution-permitted parameter, and no
        # detached trajectory can acquire an execution grant via replace().
        from ..hkb.trajectory import Trajectory
        from inspect import signature
        self.assertNotIn('execution_permitted',signature(Trajectory).parameters)
        world=World(10903,2,0.)
        frame=world.acquire(256).read(world.queries[0],('a',))
        self.assertEqual(frame.status,'inferred')
        with self.assertRaises(ValueError):replace(frame,execution_permitted=True)
        self.assertFalse(decode(frame.wire())['execution_permitted'])
        from ..hkb.joint import joint_read
        from ..hkb.navigation_frame import NavigationFrame
        joint=joint_read(world.body,world.queries[0]);nav=NavigationFrame('a','v',encode({}),joint)
        for x in (joint,nav):
            with self.assertRaises(ValueError):replace(x,execution_permitted=True)
        self.assertFalse(decode(nav.wire())['read']['execution_permitted'])
        with self.assertRaises(ValueError):replace(nav,route=encode({'execution_permitted':True})).wire()
        self.assertEqual(dict(decode(frame.wire())['inferred_levels']),dict(frame.inferred_levels))

    def test_revised_ordinal_layout_is_returned(self):
        world=World(10903,2,0.)
        for receipt in world.pins['a']:world.body.revoke(receipt)
        expected=None
        for raw in world.packets('a','a','new-layout'):
            packet=decode(raw)
            packet['after_levels']={k:(v+1)%64 for k,v in packet['after_levels'].items()}
            expected=packet['after_levels'];world.body.write(encode(packet))
        memory=world.acquire(256)
        frame=memory.read(world.queries[0],('a',))
        self.assertEqual(frame.status,'inferred')
        self.assertEqual(dict(frame.inferred_levels),expected)
        self.assertEqual(dict(decode(frame.wire())['inferred_levels']),expected)
        with self.assertRaises(ValueError):replace(frame,inferred_levels=(("agent",True),))
        from ..hkb.contract import LABELS
        self.assertNotEqual({LABELS[i]:level for i,level,_ in frame.recovered.rows},expected)
        bad=memory.read(world.queries[0],('a','b'))
        self.assertEqual(bad.status,'layout_mismatch')
        self.assertNotIn('inferred_levels',decode(bad.wire()))
