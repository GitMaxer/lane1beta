"""Small contract checks; native evidence is in independent preflight audits."""
import unittest
from replay_provenance import Pin,Provenance,credit_json
class Tests(unittest.TestCase):
    def test_credit_snapshot_nested(self):
        c={"pair_id":"actual","prefix_ids":[7],"target_token_id":50256}
        p=Pin(object(),{}, "source","event",0,"key",(7,50256),credit_json(c),"query","row")
        c["prefix_ids"][0]=9
        self.assertEqual(p.credit["prefix_ids"],[7])
        p.credit["prefix_ids"][0]=3
        self.assertEqual(p.credit["prefix_ids"],[7])
    def test_nonfinite_credit_cannot_pin(self):
        with self.assertRaises(ValueError):credit_json({"loss":float("nan")})
    def test_seal_disallows_repin(self):
        p=object.__new__(Provenance);p.sealed=False;p.seal()
        self.assertEqual(p.pin(object()),("sealed_acquisition",None))
    def test_unissued_payload_fails_before_owner_access(self):
        p=object.__new__(Provenance);p.pins={};p.writer=object()
        self.assertEqual(p.qualify({}),("unissued_payload",None))
if __name__=="__main__":unittest.main()
