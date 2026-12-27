"""CPU cross-checkpoint probe for selected PR19 scalar packing only.

Run from each pinned checkout: PYTHONPATH=.:tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python tools/probes/phase6_packed_reads_parity.py > parity.json
Compare complete JSON bytes across checkouts. For baseline copy the unchanged probe
into a temporary path and keep PYTHONPATH pointed to the baseline.
No external data, GPU or training claims.
"""
import json, random
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree, SparselyGatedCorticalMoE
from ziwago.core.multirate import MinicolumnStateHierarchy
from ziwago.cortex.next16_core import TwoCompartmentLarkumMicrocircuit, FusiZenkeCascadeMetaplasticityShield
from test_v19_spiking_language import tiny_core
rows=[]
def rec(name,*args): rows.append((name,data_sha256(args)))
for seed in (17,29,53):
 for learn in (False,True):
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
  c=tiny_core();c.enable_integrated_organism();c.learning_enabled=learn;c.life.learning_enabled=learn
  rec(('native',seed,learn,0),c.export_runtime_state(),torch.get_rng_state())
  for t in range(1,5):
   out=c.life.tick(c,torch.full((64,),.1*t),route_lock_ids=[0,1])
   rec(('native',seed,learn,t),c.export_runtime_state(),torch.get_rng_state(),out.combined_spikes,out.spike_count_window)
 for metabolic in (False,True):
  moe=SparselyGatedCorticalMoE(n_columns=2,neurons_per_column=32,n_in=16,seed=seed)
  col=moe.columns[0]; col.pyr.enable_elif_metabolic_gate=metabolic
  g=torch.Generator().manual_seed(seed)
  for t in range(5):
   ff=(torch.rand(1,16,generator=g)*3) if t!=2 else torch.zeros(1,16)
   out=col.step(x_ff=ff,x_fb=torch.zeros(1,32),f_mod=1.,vip_mod=.35,learn=False,capture_refractory_dwell=True)
   rec(('neuron',seed,metabolic,t),out.refractory_dwell_summary,out.s,export_runtime_tree(col.pyr))
 h=MinicolumnStateHierarchy(n_neurons=32,tile_size=16,cold_silence_ticks=2)
 aff=torch.zeros(32);spk=torch.zeros(32);v=torch.full((32,),-65.);ad=torch.zeros(32)
 ga=torch.linspace(-0.,.4,32);gn=torch.linspace(-0.,.2,32);gg=torch.linspace(-0.,.7,32)
 for t in range(1,5): h.update_tiers(t,aff,spk,v,ad,g_ampa=ga,g_nmda=gn,g_gaba=gg)
 aff[0]=5.; h.update_tiers(5,aff,spk,v,ad,g_ampa=ga,g_nmda=gn,g_gaba=gg)
 assert h.last_wakeup
 rec(('multirate',seed),h.last_wakeup,export_runtime_tree(h))
 mc=TwoCompartmentLarkumMicrocircuit(d_vec=16)
 g=torch.Generator().manual_seed(seed)
 for i in range(4):
  a=torch.zeros(16) if i==0 else torch.randn(16,generator=g); b=torch.randn(16,generator=g)
  out=mc.step_microcircuit(a,b,learn_sst=bool(i%2)); rec(('larkum',seed,i),out,export_runtime_tree(mc))
 shield=FusiZenkeCascadeMetaplasticityShield(d_dend=8)
 rec(('shield-empty',seed),shield.stats())
 shield._ensure(torch.ones(8,4),None)
 for i in range(4):
  shield.u_slow.copy_(torch.zeros_like(shield.u_slow) if i==0 else torch.rand(shield.u_slow.shape,generator=g)*10)
  rec(('shield',seed,i),shield.stats(),export_runtime_tree(shield))
print(json.dumps(rows))
