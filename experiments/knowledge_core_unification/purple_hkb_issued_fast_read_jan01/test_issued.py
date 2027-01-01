"""Actual source identity, guarded map and rollback tests; no fake prior."""
import unittest
from copy import copy,deepcopy
import pickle
from dataclasses import replace
from ..hkb.bound_world import paired
from ..purple_hkb_fast_tape_jan01.gate import Write
from ..purple_hkb_transfer_prior_jan01.fixture import family
from ..purple_hkb_boolean_route_jan01.fixture import build_split
from ..purple_hkb_scope_identifiability_jan01.fixture import PHASE_ROUTE
from .authority import Issuer
from .fast_gate import Gate
from .library import FastLibrary
class Issued(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle=build_split(288991,family(288993),family(288995),PHASE_ROUTE,"structured",False)
        cls.issuer=Issuer(cls.bundle.gate)
    def test_exact_identity_and_protected_metadata(self):
        g=self.issuer;t=g.tape;s=t.token;r=t.roots;v=t.versions
        self.assertTrue(g.current())
        t.token=replace(s);self.assertFalse(g.current());t.token=s
        t.roots=tuple(list(r));self.assertFalse(g.current());t.roots=r
        t.versions=tuple(list(v));self.assertFalse(g.current());t.versions=v
        self.assertTrue(g.current())
        g._base.tape=copy(t);self.assertFalse(g.current());g._base.tape=t;self.assertTrue(g.current())
        with self.assertRaises(ValueError):t._groups["fake"]=(1,0)
        with self.assertRaises(TypeError):dict.__setitem__(t._groups,"fake",(1,0))
        self.assertFalse(hasattr(t._groups,"_data"))
        with self.assertRaises(ValueError):s.maps[4]["fake"]=(1,0)
        self.assertTrue(g.current())
        self.assertFalse(hasattr(Gate,"_publish"))
        with self.assertRaises(ValueError):FastLibrary(object(),(),b"",b"")
        with self.assertRaises(ValueError):Issuer(g._base)
        for fn in (copy,deepcopy,pickle.dumps):
            with self.assertRaises(TypeError):fn(g)
    def test_actual_transaction_rollback_and_new_stamp(self):
        g=self.issuer;b=self.bundle;t=g.tape;s=t.token;r=t.roots;v=t.versions;epoch=g.owner._atlas.epoch
        z=b.fit[0];prefix=f"w{b.w.seed}-fit"
        def packet(group,rev):
            return Write(paired(z.tag+"-event-2",prefix+"-"+group,z.partition,z.ids[2],z.target_pred,z.ids[3],z.states[2],z.states[3],place=("lab",z.context,z.time),revision=rev),rev-1)
        with self.assertRaises(ValueError):g.transact([packet("red",1),replace(packet("blue",1),expected_prior=99)])
        self.assertIs(t.token,s);self.assertIs(t.roots,r);self.assertIs(t.versions,v);self.assertEqual(g.owner._atlas.epoch,epoch);self.assertTrue(g.current())
        # Actual direct base write bypass blocked by source metadata guard,
        # exact old source authority retained after original rollback.
        with self.assertRaises(ValueError):g._base.transact([packet("red",1)])
        self.assertIs(t.token,s);self.assertTrue(g.current());self.assertEqual(g.owner._atlas.epoch,epoch)
        g.transact([packet("red",1),packet("blue",1)]);self.assertIsNot(t.token,s);self.assertTrue(g.current())
        # Equal former issued token cannot revive after true source change.
        new=t.token;t.token=s;self.assertFalse(g.current());t.token=new
        self.assertTrue(g.current());g.audit()
if __name__=="__main__":unittest.main()
