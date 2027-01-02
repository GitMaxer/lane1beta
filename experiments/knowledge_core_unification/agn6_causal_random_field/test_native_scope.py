"""Scoped ABI exceptional cleanup independent from physical efficacy."""
import unittest
from types import SimpleNamespace
import torch
from ziwago.core import neuron as nm
from native_scope import scoped
from random_field import Field

class ScopeContracts(unittest.TestCase):
    def test_passthrough_nested_cleanup(self):
        owner=SimpleNamespace(moe_cortex=SimpleNamespace(columns=[]))
        old=(torch.bernoulli,nm.randn_like)
        p=torch.tensor([0.,1.])
        with self.assertRaisesRegex(RuntimeError,"intentional"):
            with scoped(owner,Field(42),"portable_both") as receipts:
                self.assertEqual(torch.bernoulli(p).tolist(),[0.,1.])
                with self.assertRaisesRegex(RuntimeError,"only one"):
                    with scoped(owner,Field(42),"observe"):pass
                self.assertEqual(receipts,{})
                raise RuntimeError("intentional")
        self.assertEqual((torch.bernoulli,nm.randn_like),old)
        with scoped(owner,Field(42),"observe") as receipts:
            self.assertEqual(receipts,{})
        self.assertEqual((torch.bernoulli,nm.randn_like),old)

if __name__=="__main__":unittest.main()
