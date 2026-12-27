"""Fixture-only cross-checkout default CAM parity.

Run the same script from the root of each exact checkout. Uses the repository's
small native fixture, never G3. Raw receipts retain clock/identity, and a second
comparison excludes ONLY wall time and process-local pointer fields; it is not
an exact raw rollback acceptance criterion.
"""
import sys,random,copy,json,hashlib,os
from pathlib import Path
import numpy as np
import torch
sys.path[:0]=[os.getcwd(),str(Path.cwd()/'tests')]
from test_v19_spiking_language import tiny_core
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.organism.trainer_handoff import data_sha256

def state(c):return data_sha256(c.export_runtime_state())

def encode(s):return [int.from_bytes(hashlib.sha256(w.encode()).digest()[:2],'big')%31 for w in s.split()]

def sdr(t):
 c=torch.zeros(8,256)
 for i in range(8):c[i,[(int(t)*13+i*11+j*37)%256 for j in range(5)]]=1
 return c.reshape(2048)

def run(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1)
 c=tiny_core();c.moe_cortex=SparselyGatedCorticalMoE(2,128,64,seed=seed);c.spiking_language_loop=CoincidenceLanguageLoop(c.moe_cortex,seed=seed+1)
 c.spiking_language_loop.ensure_tokens(list(range(32)));c.vsa_encoder.encode_token_id=sdr;c.encode_text=encode
 cfg=copy.deepcopy(c.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2;c.enable_integrated_organism(cfg)
 records={'initial':state(c)}
 hip=c.life.hippo.episodic;cue=torch.ones(hip.cfg.n_ca3);cue[::2]=-1
 got=hip.ca3_retrieve(cue);records['ca3_result']=data_sha256(got);records['after_ca3']=state(c)
 forced=c.teacher_forced_likelihood('Which neuron','neurons',native_trace_diagnostics=True)
 records['teacher_result']=data_sha256(forced);records['after_teacher']=state(c)
 with c.evaluation_context(strict_content=True):
  result=c.pure_neural_generate_response('Where brain',max_tokens=1,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0,release_adaptation=False)
  records['generation_result']=data_sha256(result);records['inside_generation']=state(c)
  records['generation_result_without_latency']=data_sha256({k:v for k,v in result.items() if k!='latency_ms'})
  snapshot=c.export_runtime_state();cache=snapshot['core'].get('_apical_episode_cache')
  if isinstance(cache,dict) and 'memory_stamp' in cache:
   # Keep tensor name, shape, dtype and version. Only local object/address
   # identity is removed from this explicitly projected comparison.
   cache['memory_stamp']=tuple((r[0],*r[3:]) if len(r)==6 else r for r in cache['memory_stamp'])
  records['inside_generation_without_process_pointers']=data_sha256(snapshot)
 records['after_generation']=state(c)
 # Actual causal native wake ticks, same deterministic input.
 for i in range(3):
  c.life.tick(c,torch.nn.functional.one_hot(torch.tensor(i+1),64).float(),hippocampal_learning_override=False)
  records[f'tick_{i+1}']=state(c)
 return records
if __name__=='__main__':
 print(json.dumps({str(seed):run(seed) for seed in (17,29,53)},sort_keys=True))
