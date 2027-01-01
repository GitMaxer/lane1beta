import unittest,copy
from .gate import Gate,changed_indices,Snapshot
class Audit(unittest.TestCase):
    def test_exact_identity_not_equal_content(self):
        old=tuple(bytearray([i])for i in range(8));self.assertEqual(changed_indices(old,tuple(old)),());new=list(old);new[3]=bytearray(old[3]);self.assertEqual(new[3],old[3]);self.assertIsNot(new[3],old[3]);self.assertEqual(changed_indices(old,tuple(new)),(3,));self.assertEqual(changed_indices(old,tuple(new),True),tuple(range(8)))
    def test_bounded_audit_tuple(self):
        with self.assertRaises(ValueError):changed_indices(None,(object(),)*9)
        with self.assertRaises(ValueError):changed_indices((object(),)*7,(object(),)*8)
    def test_block_releases_old_audit_refs(self):
        g=object.__new__(Gate);g._raw=b'old';g._issued=g._raw;g._audit_stamps=tuple(object()for _ in range(8));object.__setattr__(g,"_Gate__audit_issued",g._audit_stamps);token=object();g._token=token;g._block();self.assertIsNone(g._raw);self.assertIsNone(g._audit_stamps);self.assertIsNone(g._audit_issued);self.assertIsNot(g._token,token);self.assertFalse(g.current())
    def test_paired_external_reseal_rejected(self):
        g=object.__new__(Gate);g._raw=b"forged";g._issued=g._raw;g._audit_stamps=tuple(object()for _ in range(8))
        with self.assertRaises(AttributeError):g._audit_issued=g._audit_stamps
        self.assertFalse(g._model_identity());self.assertFalse(g.current());self.assertFalse(hasattr(g,"_run"))
    def test_no_external_source_or_snapshot(self):
        with self.assertRaises(ValueError):Gate(None,None,None)
        with self.assertRaises(ValueError):Snapshot(object(),None,bytes(32),65535,object())
        g=object.__new__(Gate)
        with self.assertRaises(TypeError):copy.copy(g)
if __name__=='__main__':unittest.main()
