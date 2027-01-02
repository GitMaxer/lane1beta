"""Synthetic ordering tests, not new physical events."""
import unittest
import numpy as np
from ziwago.memory.native_knowledge_port import Lane
from role_window import _route_key
from causal_schedule import reorder_budgeted,reorder_canonical
from types import SimpleNamespace

def fixture(equal=True):
    ls=tuple(Lane('page',name,0,np.eye(64,dtype=np.float32)[i],.5 if equal or i!=2 else .25) for i,name in enumerate(('object','relation','context')))
    e={_route_key(0,l):dict(count=1,dose=.1,mass=float(2-i),branch=1.+i) for i,l in enumerate(ls)}
    return {0:ls},e

class T(unittest.TestCase):
    def test_canonical_path_and_inverse_preserve_slot_count(self):
        inv,_=fixture()
        p=SimpleNamespace(start=10,boundary=14,position=0,deliveries=[SimpleNamespace(zone=0,requested_dose=.1,kind='relation')])
        a,d=reorder_canonical(inv,p,limit=8)
        b,_=reorder_canonical(inv,p,limit=8,sham=True)
        self.assertIs(a[0][1],inv[0][1]);self.assertIs(b[0][1],inv[0][1])
        self.assertNotEqual(tuple(map(id,a[0])),tuple(map(id,b[0])))
        self.assertTrue(d[0]['used'])
    def test_equal_slot_multiplicity_and_weights(self):
        inv,e=fixture()
        # At elapsed=4, 4 more ticks; one lane repeats and stays frozen.
        a,d=reorder_budgeted(inv,e,elapsed=4,position=0,limit=8)
        b,_=reorder_budgeted(inv,e,elapsed=4,position=0,limit=8,sham=True)
        self.assertEqual(len([g for g in d if g['used']]),1)
        self.assertIs(a[0][1],inv[0][1])
        self.assertIs(b[0][1],inv[0][1])
        self.assertEqual({id(l) for l in a[0]},{id(l) for l in inv[0]})
        self.assertNotEqual(tuple(map(id,a[0])),tuple(map(id,b[0])))
    def test_no_local_event_no_selection(self):
        inv,e=fixture()
        for v in e.values():v['mass']=0
        a,d=reorder_budgeted(inv,e,elapsed=4,position=0,limit=8)
        self.assertEqual(a,inv)
        self.assertFalse(any(g['used'] for g in d))
    def test_tied_mass_not_branch_noise(self):
        inv,e=fixture()
        for v in e.values():v['mass']=1.
        a,d=reorder_budgeted(inv,e,elapsed=4,position=0,limit=8)
        self.assertEqual(a,inv)
        self.assertFalse(any(g['used'] for g in d))
    def test_weight_inequality_refuses_permutation(self):
        inv,e=fixture(equal=False)
        a,d=reorder_budgeted(inv,e,elapsed=4,position=0,limit=8)
        self.assertEqual(a,inv)
        self.assertFalse(any(g['used'] for g in d))
    def test_unobserved_role_never_imputed(self):
        inv,e=fixture();e.pop(_route_key(0,inv[0][0]))
        a,d=reorder_budgeted(inv,e,elapsed=4,position=0,limit=8)
        self.assertEqual(a,inv)
        self.assertFalse(any(g['used'] for g in d))
if __name__=='__main__':unittest.main()
