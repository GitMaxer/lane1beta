"""CPU paired-checkout proof of SLL integer readback-only packing.

Run exact same script from main and candidate with PYTHONPATH=.:tests,
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1. Compare stdout.
Synthetic 3x128 fixtures, actual native present/predict/learn, no G3 claim.
"""
import json
import torch
from nightlab_native_fixtures import fixture
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import SpikingLanguageLoop

rows=[]
for seed in (17,29,53):
 for telemetry in (False,True):
  for silent in (False,True):
   c=fixture(seed,capacitance=.1,ff_strength=2.,dwell=3)
   l=SpikingLanguageLoop(c.moe_cortex,seed=seed+1,collect_telemetry=telemetry)
   c.spiking_language_loop=l;l.ensure_tokens(list(range(32)))
   l.learning_enabled=True;c.set_collect_telemetry(telemetry)
   for i in range(32): c.dendritic_plateau_readout._ensure_token_col(i)
   if silent:
    for col in c.moe_cortex.columns: col.pyr.theta.copy_(col.pyr.theta_base+1e6)
   init=data_sha256(c.export_runtime_state())
   out=c.life.present(c,torch.ones(64)*.1,plastic_override=not silent,
                      hippocampal_learning_override=False,route_lock_ids=[0,1]);out.language_onset=True
   scores=l.predict(out,l.token_ids)
   eventful=l.last_spike_nonzero
   assert eventful is (not silent)
   fhash=data_sha256([(f.tick_id,f.spikes_by_zone,f.mesh_activity,f.mesh_final_source) for f in out.zone_event_frames])
   pred=data_sha256(c.export_runtime_state())
   result=l.learn(out,1,l.token_ids)
   assert result['updated'] is (not silent)
   rows.append([seed,telemetry,silent,init,pred,data_sha256(c.export_runtime_state()),fhash,
                data_sha256(scores),data_sha256(result),data_sha256(torch.get_rng_state())])
print(json.dumps(rows))
