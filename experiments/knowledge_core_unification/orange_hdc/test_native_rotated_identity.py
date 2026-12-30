"""Actual native clocked component, explicit mathematical adjoint, mocked source proof."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from proposal import SourceScope
from native_rotated_identity_map import NativeRotatedIdentityMAP
from native_identity_map import identity_mask
from block_orthogonal import BlockOrthogonal
from test_native_balanced_identity_component import BalancedActual
from ziwago.cortex.spiking_language import _PREDICTIONS
from test_wave35_historical_dendritic_credit import sha
class Rotated(unittest.TestCase):
    def test_explicit_native_forward_adjoint(self):
        m,out,l,core,bridge,src,p,sel,sign=BalancedActual().fixture()
        z=NativeRotatedIdentityMAP(core,bridge,'Ada',sign,basis_seed=10901)
        q=BlockOrthogonal(10901);base=identity_mask(516,'giver','east archive','partner','Ada','context_only')
        x=torch.randn(516,generator=torch.Generator().manual_seed(7));y=torch.randn(516,generator=torch.Generator().manual_seed(9))
        x0=z._O(x*base);y0=z._O(y)*base
        self.assertAlmostEqual(float(x0.double()@y.double()),float(x.double()@y0.double()),places=5)
        np.testing.assert_allclose(x0.numpy(),q.involution((x*base).numpy(),sign.numpy()),atol=8e-7,rtol=6e-6)
        np.testing.assert_allclose(y0.numpy(),q.involution(y.numpy(),sign.numpy())*base.numpy(),atol=8e-7,rtol=6e-6)
        spy=[];old=z._transform
        def observe(v,mask,proof,transpose=False):
            r=old(v,mask,proof,transpose)
            if proof is not None:
                exact=q.involution(v.detach().numpy(),sign.numpy())*mask.numpy()if transpose else q.involution((v*mask).detach().numpy(),sign.numpy())
                np.testing.assert_allclose(r.numpy(),exact,atol=3e-6,rtol=1e-5)
                spy.append(bool(transpose))
            return r
        z._transform=observe
        with patch.object(SourceScope,'bind_selected',lambda *args:None),z.scope():
            SourceScope.bind_selected(src,core,p,sel);scores=l.predict(out,l.token_ids)
            read=z._O(l.last_features*base)
            self.assertTrue(torch.equal(scores,read@l.w_projector))
            result=l.learn(out,102,l.token_ids)
            self.assertTrue(result['updated']);self.assertEqual(z.hops[-1]['learn_reads'],2)
            self.assertEqual(spy.count(True),1);self.assertNotIn(l,_PREDICTIONS)
        m,out,l,core,bridge,src,p,sel,sign=BalancedActual().fixture()
        z=NativeRotatedIdentityMAP(core,bridge,'Ada',sign);old=l.w_projector.clone()
        with patch.object(SourceScope,'bind_selected',lambda *args:None),z.scope():
            SourceScope.bind_selected(src,core,p,sel);l.predict(out,l.token_ids);before=sha(m);src.valid=False
            with self.assertRaises(RuntimeError):l.learn(out,102,l.token_ids)
            self.assertTrue(torch.equal(old,l.w_projector));self.assertEqual(sha(m),before)
