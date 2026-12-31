import unittest
import numpy as np
from scipy import sparse
from .corpus_context_bank import Packet,ContextBank,contribution
from .corpus_ppmi_primitives import prior
from .observed_projection_basis import ObservedProjectionBasis,ProjectionQualifiedContext
class TestObservedBasis(unittest.TestCase):
    def test_guarded_withdrawal(self):
        g=np.random.default_rng(42);n=12;keys=g.normal(size=(n,64));prior_fit=[Packet.observe('prior',[[i for i in range(n)]])];p=prior(contribution(prior_fit[0],n,3),.75);fit=[Packet.observe(f'fit{i}',[g.integers(0,n,60)])for i in range(3)];basis=ObservedProjectionBasis(p,fit,width=4,seed=379,shift=0.);bp=basis.pin();support=[Packet.observe(f'support{i}',[g.integers(0,n,80)])for i in range(3)];bank=ContextBank(keys,basis.matrix(expected_pin=bp),prior_fit,support,shift=0.,min_sources=2);v=ProjectionQualifiedContext(basis,bank,expected_basis=bp,expected_bank=bank.pin());x=v.read(keys[1],expected_basis=bp,expected_bank=bank.pin());self.assertIsNotNone(x);q=basis.withdraw(fit[0].source,expected_pin=bp,expected_source=fit[0].pin);self.assertIsNone(v.read(keys[1],expected_basis=bp,expected_bank=bank.pin()));self.assertIsNone(basis.matrix(expected_pin=q))
