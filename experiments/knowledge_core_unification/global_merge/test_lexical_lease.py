"""Detached common lexical/M causal test without requiring BPE assets in CI."""
import unittest
from .wave18_lexical_lease import panel, H


class LexicalLeaseTests(unittest.TestCase):
    def test_exact_shared_owner_revision_and_revoke(self):
        # ASCII byte-like tokenizer fixture only. Actual native BPE parity is
        # exercised separately with pinned vocabulary and merge assets.
        r=panel(12301,lambda t:list(map(ord,t)),lambda ids:''.join(map(chr,ids)),H('char-fixture'))
        self.assertEqual(r['initial'],{'256':27,'512':27})
        self.assertEqual(r['swapped'],r['restored'])
        self.assertEqual(r['stale_after_dependent_revoke'],27)
        self.assertEqual(r['lexical_negatives'],4)

    def test_exact_input_binding_no_bool_or_float_alias(self):
        from .lexical_lease import input_pin
        p=H('tokenizer')
        view=(0.,)*64
        self.assertNotEqual(input_pin(p,'alpha',(1,),view),input_pin(p,'beta',(1,),view))
        for ids in ((True,), (1.,), (-1,), (50257,), []):
            with self.assertRaises(ValueError):
                input_pin(p,'alpha',ids,view)
        with self.assertRaises(ValueError):
            input_pin('not-a-pin','alpha',(1,),view)
