import unittest,copy,pickle
from types import SimpleNamespace
from ..purple_hkb_triple_route_jan01.gate import State
from .gate import ExactBase
from .gate import Gate,Snapshot
class Authority(unittest.TestCase):
    def test_external_owner_and_snapshot_rejection(self):
        with self.assertRaises(ValueError):Gate(None,None,None)
        with self.assertRaises(ValueError):Snapshot(object(),None,bytes(32),65535,object())
    def test_normal_clone_rejection(self):
        # No source trust can be established by serialization/copy even of
        # an uninitialized public class object.
        g=object.__new__(Gate)
        with self.assertRaises(TypeError):copy.copy(g)
        with self.assertRaises(TypeError):copy.deepcopy(g)
        with self.assertRaises(TypeError):pickle.dumps(g)
    def test_exact_source_token_heap_separate(self):
        def make(n):
            g=object.__new__(ExactBase);a=SimpleNamespace(payload=bytes(n));b=SimpleNamespace(payload=bytes(n));g.actual=SimpleNamespace(tape=SimpleNamespace(token=a));g.independent=SimpleNamespace(tape=SimpleNamespace(token=b));g._mode='strict';g.state=State(SimpleNamespace(tapes=()),b'',b'',(),b'',a,b);g._issued=g.state;return g
        self.assertEqual(make(16).size(),make(1_000_000).size())
    def test_independent_audit_failure_latches_block(self):
        g=object.__new__(Gate);g._blocked=False
        with self.assertRaises((ValueError,AttributeError)):g._verified_audit(None)
        self.assertTrue(g._blocked);self.assertFalse(g.current())
    def test_paired_raw_reseal_and_permit_rejection(self):
        g=object.__new__(Gate);g._blocked=False;g._raw=b"forged";g._issued=g._raw
        self.assertFalse(g._model_identity());self.assertFalse(g.current());self.assertFalse(hasattr(g,"_run"))
    def test_external_publication_rejection(self):
        g=object.__new__(Gate);g._permit=None
        with self.assertRaises(ValueError):g._publish(b'arbitrary baked state')
if __name__=='__main__':unittest.main()
