import json, random
import numpy as np
import torch
from test_v19_spiking_language import tiny_core
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.organism.trainer_handoff import data_sha256

torch.set_num_threads(1)
results=[]
for seed in (17,29,53):
 for bank in ('empty','matched','reject'):
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);c=tiny_core()
  loop=c.spiking_language_loop;loop.ensure_tokens([5,12,c.eos_token_id]);prompt='neurons not inhibit sensory signals.'
  ids=c.encode_text(prompt);old=c.clause_content_ids(ids);q=c.compute_stimulus_vec64(old)
  if bank!='empty':ReadoutBanks._imprint_ca3_pole(c.dendritic_plateau_readout,q if bank=='matched' else -q,old,[5],1.5)
  before=data_sha256(c.export_runtime_state())
  with c.evaluation_context():
   raw=c.compute_stimulus_vec64(ids);c.moe_cortex.release_fast_spike_adaptation();q,poles,_=c._prepare_language_query(prompt,raw,fast=True)
   ca3=(c.last_selected_ca3_pole_indices,c.last_selected_ca3_pole_resonances,c.last_ca3_top1_resonance)
   c.son_column.reset_for_new_stimulus(q,initial_epistemic_drive=1.);q=c._decoder_query(q,poles)
   ids,scores,out,_=c._language_token_distribution(q,[],0,use_tdr=True)
   obs=data_sha256((q,poles,ca3,ids,scores,loop.last_features,loop.last_spike_nonzero,
                     tuple((f.tick_id,f.spikes_by_zone,f.mesh_final_source) for f in out.zone_event_frames), c.chemistry.tick))
  assert data_sha256(c.export_runtime_state())==before
  with c.evaluation_context():
   result=c.pure_neural_generate_response(prompt,max_tokens=3)
   generated=data_sha256((result['pure_weight_generated_response'],result['generation_finish_reason'],c.last_token_evidence_trace,c.chemistry.tick))
  assert data_sha256(c.export_runtime_state())==before
  results.append(dict(seed=seed,bank=bank,before=before,obs=obs,generated=generated))
print(json.dumps(results))
