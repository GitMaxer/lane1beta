import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from native_epistemic_map import NativeEpistemicMAP
from native_context_map import atom
from native_identity_map import identity_mask
from test_native_rehearsal_component import ActualCapture
from test_native_balanced_identity_component import BalancedActual
from test_wave35_historical_dendritic_credit import sha
from proposal import SourceScope

class EpistemicActual(unittest.TestCase):
    def test_unqualified_actual_stamp(self):
        m,out,l=ActualCapture().fixture();core=SimpleNamespace(spiking_language_loop=l,encode_text=lambda x:[1,2])
        call=SimpleNamespace(source_id='neg-x',preparation=[{'bound':False,'actual_source_ids':[1,2]}])
        bridge=SimpleNamespace(core=core,active=call,declared={'neg-x':SimpleNamespace(prompt='negative observed')})
        a=NativeEpistemicMAP(core,bridge,'epistemic')
        with a.scope():
            scores=l.predict(out,l.token_ids);mask=atom(516,'epistemic-source-availability','unqualified').to(l.last_features)
            self.assertTrue(torch.equal(scores,(l.last_features*mask)@l.w_projector))
            r=l.learn(out,102,l.token_ids);self.assertTrue(r['updated']);self.assertEqual(a.hops[-1]['reads'],2)
    def test_qualified_current_and_revoked(self):
        for revoked in(False,True):
            m,out,l,c,b,src,p,sel,_=BalancedActual().fixture();lease=object();state=[True]
            b.query_registry=object();b.fact_registry=SimpleNamespace(qualify=lambda *a:('QUALIFIED',lease)if state[0]else('MISSING',None),
                    current=lambda *a:state[0],release=lambda x:None)
            b.active.preparation=[{'bound':True,'actual_source_ids':[1]}]
            a=NativeEpistemicMAP(c,b,'epistemic');W=l.w_projector.clone()
            with patch.object(SourceScope,'bind_selected',lambda *args:None),a.scope():
                SourceScope.bind_selected(src,c,p,sel);scores=l.predict(out,l.token_ids)
                mask=identity_mask(516,'giver','east archive','partner','Ada','identity_context').to(l.last_features)
                self.assertTrue(torch.equal(scores,(l.last_features*mask)@l.w_projector))
                if revoked:
                    state[0]=False;before=sha(m)
                    with self.assertRaises(RuntimeError):l.learn(out,102,l.token_ids)
                    self.assertTrue(torch.equal(l.w_projector,W));self.assertEqual(sha(m),before)
                else:self.assertTrue(l.learn(out,102,l.token_ids)['updated'])
