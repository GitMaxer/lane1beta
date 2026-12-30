"""Actual native clocked component with explicitly mocked source proof only."""
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch
import torch
from proposal import SourceScope
from ziwago.cortex.spiking_language import _PREDICTIONS
from test_native_rehearsal_component import ActualCapture
from native_flat_scope import t_sha
from local_margin_credit import CreditPolicy
from native_source_synaptic_bank import NativeSourceSynapticBank,digest

class RoutedBank(unittest.TestCase):
    def fixture(self):
        m,out,l=ActualCapture().fixture();_PREDICTIONS.pop(l,None)
        core=SimpleNamespace(spiking_language_loop=l,prep_count=0);bridge=SimpleNamespace(core=core,active=None)
        def prepare(q,*args,**kw):core.prep_count+=1;return q
        core._prepare_language_sequence=prepare
        @contextmanager
        def scope(sid,**kw):
            call=SimpleNamespace(source_id=sid,proposal=None,selected=None);bridge.active=call
            try:yield call
            finally:bridge.active=None
        bridge.scope=scope
        src=SimpleNamespace(valid=True);p=SimpleNamespace(cue=SimpleNamespace(identity='Ada'));sel=torch.ones(64)
        def proof(c,b,binding):
            call=binding[3]
            return dict(source_id=call.source_id,revision=0,raw_sha='a'*64,fact_evidence='b'*64,selected_sha=t_sha(sel))if src.valid and call.proposal is p and call.selected is sel else None
        return m,out,l,core,bridge,src,p,sel,proof
    def test_exact_route_and_unknown_no_private(self):
        m,out,l,core,bridge,src,p,sel,proof=self.fixture()
        base=l.w_projector;root=t_sha(base);router=NativeSourceSynapticBank(core,bridge,'Ada')
        with patch.object(SourceScope,'bind_selected',lambda *args:None),patch('native_source_synaptic_bank.source_proof',proof),router.scope():
            with CreditPolicy('waterfill',cap=256).scope(l,50256),bridge.scope('observed-new',writing=True):
                SourceScope.bind_selected(src,core,p,sel)
                self.assertIs(l.w_projector,base);bridge.active.proposal=p;bridge.active.selected=sel;core._prepare_language_sequence(sel)
                self.assertIsNot(l.w_projector,base)
                l.predict(out,l.token_ids);r=l.learn(out,102,l.token_ids);self.assertTrue(r['updated'])
            self.assertIs(l.w_projector,base);self.assertEqual(t_sha(base),root)
            d=digest(router.bank);self.assertEqual(router.bank.commits,1)
            with bridge.scope('unknown'):
                src.valid=False;SourceScope.bind_selected(src,core,p,sel);bridge.active.proposal=p;bridge.active.selected=sel;core._prepare_language_sequence(sel);self.assertIs(l.w_projector,base)
            self.assertEqual(d,digest(router.bank))
        state=l.export_state_dict();l.load_state_dict(state,remove_missing_attributes=True)
        self.assertIs(l.w_projector,base);self.assertEqual(t_sha(base),root);self.assertEqual(d,digest(router.bank))
        router.close()
    def test_revocation_refuses_before_native_learning(self):
        m,out,l,core,bridge,src,p,sel,proof=self.fixture()
        base=l.w_projector;root=t_sha(base);router=NativeSourceSynapticBank(core,bridge,'Ada')
        with patch.object(SourceScope,'bind_selected',lambda *args:None),patch('native_source_synaptic_bank.source_proof',proof),router.scope():
            with self.assertRaises(RuntimeError):
                with bridge.scope('observed-new',writing=True):
                    SourceScope.bind_selected(src,core,p,sel);bridge.active.proposal=p;bridge.active.selected=sel;core._prepare_language_sequence(sel);l.predict(out,l.token_ids)
                    src.valid=False;l.learn(out,102,l.token_ids)
            self.assertIs(l.w_projector,base);self.assertEqual(t_sha(base),root);self.assertEqual(router.bank.commits,0)
        router.close()

    def test_dense_native_update_fails_explicit_bank_bound(self):
        m,out,l,core,bridge,src,p,sel,proof=self.fixture()
        base=l.w_projector;root=t_sha(base);router=NativeSourceSynapticBank(core,bridge,'Ada')
        with patch.object(SourceScope,'bind_selected',lambda *args:None),patch('native_source_synaptic_bank.source_proof',proof),router.scope():
            with self.assertRaisesRegex(RuntimeError,'column capacity'):
                with bridge.scope('observed-new',writing=True):
                    SourceScope.bind_selected(src,core,p,sel);bridge.active.proposal=p;bridge.active.selected=sel;core._prepare_language_sequence(sel);l.predict(out,l.token_ids);l.learn(out,102,l.token_ids)
            self.assertIs(l.w_projector,base);self.assertEqual(t_sha(base),root);self.assertEqual(router.bank.commits,0)
        router.close()

    def test_refusal_between_actual_bind_and_physical_prepare(self):
        for bad in ('revoked','wrong_cue','unassigned'):
            m,out,l,core,bridge,src,p,sel,proof=self.fixture()
            base=l.w_projector;root=t_sha(base);router=NativeSourceSynapticBank(core,bridge,'Ada')
            with patch.object(SourceScope,'bind_selected',lambda *args:None),patch('native_source_synaptic_bank.source_proof',proof),router.scope():
                with self.assertRaises(RuntimeError):
                    with bridge.scope('observed-new',writing=True):
                        SourceScope.bind_selected(src,core,p,sel);self.assertIs(l.w_projector,base)
                        if bad!='unassigned':bridge.active.proposal=p;bridge.active.selected=sel
                        if bad=='revoked':src.valid=False
                        core._prepare_language_sequence(sel if bad!='wrong_cue'else -sel)
            self.assertEqual(core.prep_count,0);self.assertIs(l.w_projector,base);self.assertEqual(t_sha(base),root);self.assertEqual(router.bank.commits,0);router.close()
