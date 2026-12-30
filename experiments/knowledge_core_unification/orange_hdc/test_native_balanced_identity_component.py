import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from proposal import SourceScope
from native_balanced_identity_map import NativeBalancedIdentityMAP
from native_identity_map import identity_mask
from test_native_rehearsal_component import ActualCapture
from ziwago.cortex.spiking_language import _PREDICTIONS
from test_wave35_historical_dendritic_credit import sha
class BalancedActual(unittest.TestCase):
    def fixture(self):
        m,out,l=ActualCapture().fixture();core=SimpleNamespace(spiking_language_loop=l)
        sel=torch.ones(64);p=SimpleNamespace(qualification='source_only',slot_permit=None,
            cue=SimpleNamespace(identity='Ada',role='giver',revision=0),context=SimpleNamespace(identity='east archive'),operation='partner')
        call=SimpleNamespace(source_id='train-current',proposal=p,selected=sel)
        bridge=SimpleNamespace(core=core,active=call)
        src=SimpleNamespace(declaration=SimpleNamespace(source_id=call.source_id),valid=True)
        src.validate_current=lambda owner,proposal:src.valid and owner is core and proposal is p
        src.resolve_selected=lambda owner,value:p if src.valid and owner is core and value is sel else None
        sign=torch.where(torch.arange(516)%3==0,-1.,1.)
        return m,out,l,core,bridge,src,p,sel,sign
    def test_actual_full_vocab_stamped_inverse_and_revocation(self):
        for revoke in(False,True):
            m,out,l,core,bridge,src,p,sel,sign=self.fixture()
            x=NativeBalancedIdentityMAP(core,bridge,'Ada',sign);orig=l.w_projector.clone()
            with patch.object(SourceScope,'bind_selected',lambda *args:None),x.scope():
                SourceScope.bind_selected(src,core,p,sel)
                scores=l.predict(out,l.token_ids)
                mask=identity_mask(516,'giver','east archive','partner','Ada','context_only')*sign
                self.assertTrue(torch.equal(l.decoder_input(l.last_features),l.last_features*mask))
                self.assertTrue(torch.equal(l.last_features*mask*mask,l.last_features))
                self.assertTrue(torch.equal(scores,(l.last_features*mask)@l.w_projector))
                if revoke:
                    before=sha(m);src.valid=False
                    with self.assertRaises(RuntimeError):l.learn(out,102,l.token_ids)
                    self.assertTrue(torch.equal(l.w_projector,orig));self.assertEqual(sha(m),before)
                    self.assertIn(l,_PREDICTIONS)
                else:
                    r=l.learn(out,102,l.token_ids);self.assertTrue(r['updated'])
                    self.assertEqual(x.hops[-1]['learn_reads'],2);self.assertTrue(x.hops[-1]['bound'])
                    self.assertNotIn(l,_PREDICTIONS)
