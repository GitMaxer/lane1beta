import unittest,torch
from .atomic_role_binding import AtomicRole
from .directed_role_geometry import batch
class TestAtomic(unittest.TestCase):
    def test_only_witnessed_token_attention(self):
        m=AtomicRole(8);m.witnessed[2]=True
        x,mask=batch([(1,2,3),(3,3)],{1:2,2:3,3:4})
        p,z,a,live=m(x,mask)
        self.assertTrue(bool(live[0]));self.assertFalse(bool(live[1]))
        self.assertEqual(float(a[0,0].sum()),2.);self.assertEqual(float(a[0,1:].sum()),0.);self.assertEqual(float(a[1].sum()),0.)
