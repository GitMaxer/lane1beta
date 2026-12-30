import unittest,os,json
from pathlib import Path
from contextlib import contextmanager
from types import SimpleNamespace
import torch
import torch.nn.functional as F
import panel as rp
from proposal import SourceScope
from nightlab_native_fixtures import fixture
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
from bpe_input import BPECodec
from fast_compact_tdr import E
from benchmark_prepared_fact_view import actual
from native_source_synaptic_bank import NativeSourceSynapticBank
from native_dht_source_witness import source_proof
from native_flat_scope import t_sha
from local_margin_credit import CreditPolicy
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class RealSourceBank(unittest.TestCase):
 def make(self):
    assets=Path(os.environ['ORANGE_BPE_ASSETS']);codec=BPECodec(assets);e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=175)
    c=fixture(19,capacitance=.1,ff_strength=2.,dwell=6);l=c.spiking_language_loop;l.learning_enabled=True;l.ensure_tokens(tuple(range(50257)));l.representation_updates_enabled=False;l.mesh_synapse_updates_enabled=False
    c._id_to_token_raw={v:k for k,v in json.loads((assets/'vocab.json').read_text()).items()};c.encode_text=lambda prompt:list(codec.tokens(prompt.encode('utf-8'))[0]);c.get_vec64=e.project_token_to_cortex
    qreg,fr,queries=actual();declared={q.source_id:q for q in rp.source_panel()};q=declared['train-0-1-giver-0'];cue,ctx=next((a,b)for a,b,op in queries if a.source_id==q.source_id)
    bridge=SimpleNamespace(core=c,declared=declared,query={q.source_id:(cue,ctx)},query_registry=qreg,fact_registry=fr,active=None)
    @contextmanager
    def scope(sid,**kw):
        call=SimpleNamespace(source_id=sid,proposal=None,selected=None);bridge.active=call
        try:yield call
        finally:bridge.active=None
    bridge.scope=scope
    def physical(qv,*args,**kw):
        out=c.life.present(c,qv,plastic_override=False,hippocampal_learning_override=False,route_lock_ids=[0,1]);out.language_onset=True;return out
    c._prepare_language_sequence=physical
    return c,l,bridge,q,cue,ctx
 def selected(self,c,bridge,q,cue,ctx):
    ids=c.encode_text(q.prompt);s=SourceScope(c,q,cue,ctx,bridge.query_registry,bridge.fact_registry,ids,_GPT2_BYTE_DECODER,bridge.declared)
    qraw=F.normalize(torch.stack([c.get_vec64(t)for t in ids]).sum(0),dim=0);clause=s.capture_clause(c,ids,qraw);p=s.propose(c,clause,qraw,qualification='source_only');self.assertIsNotNone(p);return s,p,p.anchor64.clone()
 def test_real_source_bpe_assignment_and_actual_native_credit(self):
    c,l,bridge,q,cue,ctx=self.make();base=l.w_projector;root=t_sha(base);router=NativeSourceSynapticBank(c,bridge,q.cue.literal);s,p,chosen=self.selected(c,bridge,q,cue,ctx)
    try:
        with router.scope():
            with CreditPolicy('waterfill',cap=256).scope(l,50256),bridge.scope(q.source_id,writing=True)as call:
                s.bind_selected(c,p,chosen);self.assertIs(l.w_projector,base)
                self.assertIsNone(source_proof(c,bridge,(s,p,chosen,call)))
                call.proposal=p;call.selected=chosen;proof=source_proof(c,bridge,(s,p,chosen,call));self.assertIsNotNone(proof)
                out=c._prepare_language_sequence(chosen);self.assertIsNot(l.w_projector,base)
                scores=l.predict(out,l.token_ids);self.assertEqual(scores.numel(),50257);self.assertTrue(l.last_spike_nonzero)
                # Isolated genuine local physical credit; arbitrary exercise target,
                # not a claimed source-fact response or whole-organism training.
                z=l.learn(out,102,l.token_ids);self.assertTrue(z['updated'])
        self.assertIs(l.w_projector,base);self.assertEqual(t_sha(base),root);self.assertEqual(router.bank.commits,1);self.assertTrue(router.bank.banks[q.cue.literal][0].numel()>0)
    finally:s.close();router.close();bridge.fact_registry.close()
 def test_actual_revoked_source_refuses_before_tick(self):
    c,l,bridge,q,cue,ctx=self.make();base=l.w_projector;root=t_sha(base);router=NativeSourceSynapticBank(c,bridge,q.cue.literal);s,p,chosen=self.selected(c,bridge,q,cue,ctx);tick=c.chemistry.tick
    try:
        with router.scope():
            with self.assertRaises(RuntimeError):
                with bridge.scope(q.source_id,writing=True)as call:
                    s.bind_selected(c,p,chosen);call.proposal=p;call.selected=chosen;bridge.query_registry.revoke(cue.occurrence_id);c._prepare_language_sequence(chosen)
        self.assertEqual(c.chemistry.tick,tick);self.assertIs(l.w_projector,base);self.assertEqual(t_sha(base),root);self.assertEqual(router.bank.commits,0)
    finally:s.close();router.close();bridge.fact_registry.close()
 def test_actual_independent_fact_revocation_refuses_before_tick(self):
    c,l,bridge,q,cue,ctx=self.make();base=l.w_projector;root=t_sha(base);router=NativeSourceSynapticBank(c,bridge,q.cue.literal);s,p,chosen=self.selected(c,bridge,q,cue,ctx);tick=c.chemistry.tick
    witnesses=[f for f in rp.observed_facts()if f.context.literal==q.context.literal and getattr(f,q.cue.role).literal==q.cue.literal]
    self.assertTrue(len(witnesses)>=2);f=witnesses[0]
    occ=next(r for r in bridge.fact_registry.sources._occ.values()if r.source_id==f.source_id and r.role=='giver')
    try:
        with router.scope():
            with self.assertRaises(RuntimeError):
                with bridge.scope(q.source_id,writing=True)as call:
                    s.bind_selected(c,p,chosen);call.proposal=p;call.selected=chosen;self.assertIsNotNone(source_proof(c,bridge,(s,p,chosen,call)))
                    bridge.fact_registry.sources.revoke(occ.occurrence_id);self.assertIsNone(source_proof(c,bridge,(s,p,chosen,call)));c._prepare_language_sequence(chosen)
        self.assertEqual(c.chemistry.tick,tick);self.assertIs(l.w_projector,base);self.assertEqual(t_sha(base),root);self.assertEqual(router.bank.commits,0)
    finally:s.close();router.close();bridge.fact_registry.close()
