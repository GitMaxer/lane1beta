import unittest,hashlib
from types import SimpleNamespace
import torch
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.organism.trainer_handoff import data_sha256
from native_flat_scope import t_sha
from native_current_source_rows import exact_current_payloads
class CurrentRow(unittest.TestCase):
 def test_actual_owned_payload_and_refusals(self):
    d=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=5);d.episodic.vsa_dht.next_ep_id=17;q=torch.arange(1,65,dtype=torch.float)
    self.assertTrue(d.store_episode(torch.ones(1,32),torch.zeros(1,96),q[None],.1,.1,language_payload={'query':q,'target_ids':[7,50256],'key':'actual'}))
    ep=d.episodic;row=ep.episodes[0];payload=row[5];key=('person','giver','scope','id','context','partner')
    src=SimpleNamespace(key=key[:4],context=SimpleNamespace(literal=key[4]),operation=key[5],raw=b'actual',prompt='actual')
    cue=SimpleNamespace(revision=0);ctx=SimpleNamespace();state={'query':True,'fact':True,'proof':True,'releases':0}
    proof=dict(source_id='source',fact_evidence='f'*64,fact_epoch=20)
    s=dict(source_id='source',revision=0,raw_sha=hashlib.sha256(src.raw).hexdigest(),source_bpe=[1],fact_evidence=proof['fact_evidence'],fact_epoch=20,selected_sha=t_sha(q))
    w=dict(episode_id=17,source=s,payload_sha=data_sha256(payload),physical_row_sha=data_sha256(row[:5]))
    permit=SimpleNamespace(evidence_digest=proof['fact_evidence'],fact_epoch=20)
    def release(p):state['releases']+=1
    registry=SimpleNamespace(qualify=lambda *a:('QUALIFIED',permit),current=lambda *a:state['fact'],release=release)
    bridge=SimpleNamespace(declared={'source':src},query={'source':(cue,ctx)},query_registry=SimpleNamespace(current=lambda r:state['query']),fact_registry=registry)
    core=SimpleNamespace(life=SimpleNamespace(hippo=d),encode_text=lambda p:[1])
    adapter=SimpleNamespace(core=core,bridge=bridge,witnesses=[w],roster={17:dict(key=key)},verify_rows=lambda obj:self.assertIs(obj,ep.vsa_dht),current=lambda:proof if state['proof']else None)
    root=data_sha256(row)
    self.assertIs(exact_current_payloads(adapter,[17],proof)[17],payload)
    self.assertEqual(root,data_sha256(row));self.assertEqual(state['releases'],1)
    for k in ('query','fact','proof'):
     state[k]=False
     with self.assertRaises((ValueError,RuntimeError)):exact_current_payloads(adapter,[17],proof)
     state[k]=True
    with self.assertRaises((ValueError,RuntimeError)):exact_current_payloads(adapter,[18],proof)
    payload['target_ids'][0]=8
    with self.assertRaises((ValueError,RuntimeError)):exact_current_payloads(adapter,[17],proof)
