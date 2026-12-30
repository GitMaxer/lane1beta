import unittest,torch
from parity_scope_cow import make,restore,receipt_pin
from dataclasses import replace
from native_flat_scope import t_sha
class Cow(unittest.TestCase):
 def test_exact_qualified_and_refused(self):
    a=torch.zeros(8,12,dtype=torch.float64);b=a.clone();b[:3,2]=.04
    o=make(a,b,3,'B','g3');pin=receipt_pin(o)
    self.assertEqual(t_sha(restore(a,o,'B','g3',pin)),t_sha(b))
    for src,gen in [('C','g3'),('B','g2')]:
        with self.assertRaises(ValueError):restore(a,o,src,gen,pin)
    m=a.clone();m[0,0]=1.
    with self.assertRaises(ValueError):restore(m,o,'B','g3',pin)
    with self.assertRaises(ValueError):restore(a,replace(o,target_sha='bad'),'B','g3',pin)
    o.values[0,0]=.05
    with self.assertRaises(ValueError):restore(a,o,'B','g3',pin)
