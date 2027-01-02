"""Numerical nested-face contract, not native learning evidence."""
import unittest
import numpy as np
from test_agn10b import point
from agn10_manifold import Tube
from schedule_lock import exact_chord
from risk_face import nested_face_chord

class Face(unittest.TestCase):
    def tube(self):
        p=point(m=np.full(64,.8));risk=np.zeros(64,bool);risk[0]=True
        t=Tube(p,risk);raw=np.zeros(64);raw[:2]=(-1.,1.)
        w=t.fiber.steer(raw);return t,w
    def test_stricter_face_exact_rescue(self):
        t,w=self.tube();target=.025
        def accept(d,y,cost):
            return True if y[0]==t.base[0] and y[1]>t.base[1] else None
        self.assertIsNone(exact_chord(t,w,target,t.max_chord(.45),.8,accept))
        r,m=nested_face_chord(t,w,target,t.max_chord(.45),.8,accept)
        self.assertIsNotNone(r);self.assertTrue(m["rescued"])
        self.assertEqual(t.p.physical(r["direction"])[0],t.base[0])
        self.assertLessEqual(abs(r["cost"]-target),3e-6)
        self.assertAlmostEqual(np.linalg.norm(r["direction"]),1.,places=10)
        self.assertAlmostEqual(float(t.p.c@(r["direction"]-t.p.direction)),0.,places=10)
    def test_no_override_of_final_acceptance(self):
        t,w=self.tube()
        r,m=nested_face_chord(t,w,.025,t.max_chord(.45),.8,lambda *args:None)
        self.assertIsNone(r);self.assertFalse(m["rescued"]);self.assertGreater(m["trials"],0)
    def test_direct_solution_unchanged(self):
        t,w=self.tube()
        r,m=nested_face_chord(t,w,.025,t.max_chord(.45),.8,lambda *args:True)
        s=exact_chord(t,w,.025,t.max_chord(.45),.8,lambda *args:True)
        self.assertTrue(np.array_equal(r["direction"],s["direction"]))
        self.assertEqual(m["trials"],0)
