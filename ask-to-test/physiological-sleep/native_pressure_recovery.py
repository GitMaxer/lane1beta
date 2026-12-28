"""Predeclared recovery-of-access hypothesis under high initial pressure, on already acquired native A owner; not retention from blocked baseline.
Separate no-explicit-sleep physical idle control at matched elapsed ticks.
No claims from an incomplete sleep or evaluation of an asleep state.
"""
import argparse,json,random,tempfile,time,gzip,hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism_core import ZiwagoOrganism
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from tools.probes.native_full_vocab_retention import panel,free,check_vocab
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--anchor',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--mode',choices=('sleep','idle'),required=True);p.add_argument('--ticks',type=int,default=4096);a=p.parse_args()
assert 1<=a.ticks<=4096
torch.set_num_threads(1);random.seed(137);np.random.seed(137);torch.manual_seed(137)
def emit(x):print(json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
def jsafe(x):
 if isinstance(x,torch.Tensor):return x.detach().cpu().tolist()if x.numel()<=256 else {'shape':list(x.shape),'sha':data_sha256(x)}
 if isinstance(x,dict):return {str(k):jsafe(v)for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [jsafe(v)for v in x]
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,float) and not np.isfinite(x):return None
 return x if x is None or isinstance(x,(int,float,str,bool))else repr(type(x))
def digest(c):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
ref=[json.loads(l)for l in gzip.open(a.reference,'rt')]
expected=next(r['before']for r in ref if r['stage']=='isolated_native_SWR'and r['arm']=='read-only'and r['window']==0)
acquired={r['case_id']for r in next(r['rows']for r in ref if r['stage']=='after_A_fit')if r['family']=='A'and r['exact_eos']}
assert len(acquired)==6
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=137,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));c.spiking_language_loop.ensure_tokens(ids)
cases,_=panel(c,size='tiny');cases=[r for r in cases if r.family in ('A','B')]
with tempfile.TemporaryDirectory(prefix='actual_sleep_') as tmp:
 with patch('ziwago.organism_core.ZiwagoPureSynapticDialogueOrganismV14',return_value=c):
  w=ZiwagoOrganism(root=a.assets,seed=137,workers=1,cpu_threads=1,knowledge_dir=Path(tmp),integration_config=c.life.cfg,auto_load_checkpoint=False)
 c.load_runtime_state(torch.load(a.anchor,map_location='cpu',weights_only=True),remove_missing_attributes=True)
 loop=c.spiking_language_loop;h=c.life.hippo.episodic;mesh=c.moe_cortex.synaptic_mesh
 def components():
  return {'full_sha':digest(c),'W_sha':data_sha256(loop.w_projector),'E_sha':data_sha256(loop.mesh_vector_encoder),'T_sha':data_sha256(loop.temporal_encoder),
      'mesh_sha':data_sha256((mesh.zone_connection_weights,mesh.recurrent_connection_weights)),
      'core_weights_sha':data_sha256([[(getattr(col,k).w_slow,getattr(col,k).w_fast,getattr(col,k).mask)for k in('w_ff','w_rec','w_fb')]for col in c.moe_cortex.columns]),
      'ep_bank_sha':data_sha256(h.episodes),'ep_count':len(h.episodes),'swr_apical_sha':data_sha256(c.dendritic_plateau_readout.w_swr_dend_out),
      'swr_sequence_sha':data_sha256(h.w_ca3_seq),'clock':int(c.chemistry.tick),'cortex_clock':int(c.moe_cortex.global_clock_tick)}
 anchor=components()
 emit({'stage':'start','source_commit':'5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f','runtime_source_sha':runtime_source_sha256(),'mode':a.mode,'requested_cap':a.ticks,
       'actual_native_owner':anchor,'reference_full_sha':expected['full_sha'],'actual_native_config':{'nrem_min_ms':c.chemistry.physiology_cfg.nrem_min_ms,'rem_duration_ms':c.chemistry.physiology_cfg.rem_duration_ms,'max_sleep_ticks':c.life.cfg.max_sleep_ticks}})
 assert anchor['full_sha']==expected['full_sha'] and anchor['W_sha']==expected['W_sha'] and anchor['ep_bank_sha']==expected['ep_bank_sha'] and c.chemistry.is_awake
 assert c.learning_enabled and c.life.learning_enabled
 # Explicit disposable initial chemistry challenge used in CAM XXIV; not natural acquisition state or gate override.
 ch=c.chemistry
 ch.zone_ado.fill_(.7);ch.s.ach=.41;ch.process_s=.6;ch.s.ado=.6
 conditioned=components()
 assert all(conditioned[k]==anchor[k]for k in ('W_sha','E_sha','T_sha','ep_bank_sha','mesh_sha','core_weights_sha','clock'))
 emit({'stage':'initial_pressure_condition','before':anchor,'conditioned':conditioned,
       'zone_ado':ch.zone_ado.tolist(),'actual_ach':float(ch.s.ach),'global_ado':float(ch.s.ado),'process_s':float(ch.process_s),'awake':bool(ch.is_awake)})
 anchor=conditioned
 # Actual wrapper callback path must preserve the baseline native behavioral acquisition.
 def evaluate(stage,subset):
  assert c.chemistry.is_awake
  digest_before=components()
  with ExternalEvaluationBackupCache() as cache:rr=[free(c,r,ids,cache,recovery=1,release=True,max_tokens=3)for r in subset]
  assert components()==digest_before
  emit({'stage':stage,'actual_rows':rr,'exact_restore':True,'owner':digest_before})
  return rr
 before=evaluate('baseline_A',[r for r in cases if r.family=='A'])
 conditioned_acquired={r['case_id']for r in before if r['exact_eos']}
 held=sum(r['split']=='heldout' and r['case_id'] in conditioned_acquired for r in before)
 emit({'stage':'conditioned_acquisition','A_retained_from_original':len(acquired&conditioned_acquired),'conditioned_A_exact':len(conditioned_acquired),'heldout':held})
 # New separate hypothesis: actual wake/sleep can restore access to original acquired identities
 # after a reversible physiology-only block. Do not relabel this a conditioned retention cohort.
 assert len(acquired)==6
 emit({'stage':'recovery_preregister','original_acquired':sorted(acquired),
     'conditioned_exact':len(conditioned_acquired),'conditioned_heldout':held,
     'scope':'Recovery of prior acquired skill, not conditioned acquisition retention; no changes after onset'})
 t0=time.perf_counter();start=int(c.chemistry.tick);cstart=int(c.moe_cortex.global_clock_tick);phase_start=len(c.chemistry.phase_events);last=start;budget=a.ticks
 while int(c.chemistry.tick)-start<budget:
  remaining=budget-(int(c.chemistry.tick)-start);n=min(64,remaining)
  if a.mode=='sleep':
   r=w.sleep_cycle(max_ticks=n,requested=True)
  else:
   # Actual native idle control; natural spontaneous sleep not suppressed.
   for _ in range(n):c.life.tick(c,torch.zeros(c.moe_cortex.n_in))
   r=getattr(c.life,'sleep_report',{})
  tick=int(c.chemistry.tick);ctick=int(c.moe_cortex.global_clock_tick)
  assert 0<tick-last<=n and ctick-cstart==tick-start
  last=tick;ch=c.chemistry
  emit({'stage':'physical_chunk','actual_ticks':tick-start,'phase':ch.phase,'awake':bool(ch.is_awake),
    'actual_ATP':ch.zone_atp.tolist(),'actual_ACh':float(ch.s.ach),'actual_ado':float(ch.s.ado),'actual_pressure':float(ch.process_s),
    'replay_events':c.life.replay_events,'replay_synapses':c.life.replay_synapses,'swr_gate':jsafe(r.get('hippocampus_swr_gate',{})),
    'actual_swr_stats':jsafe(r.get('hippocampus_sleep',{})),'wall_seconds':time.perf_counter()-t0})
  if a.mode=='sleep' and bool(ch.is_awake):break
 end=components();emit({'stage':'physical_end','actual_ticks':end['clock']-start,'awake':bool(c.chemistry.is_awake),'phase':c.chemistry.phase,
    'phase_events':jsafe(c.chemistry.phase_events[phase_start:]),'before':anchor,'after':end,'sleep_report':jsafe(getattr(c.life,'sleep_report',{})),'wall_seconds':time.perf_counter()-t0})
 if not c.chemistry.is_awake:
  emit({'stage':'summary','status':'not_awake_after_budget','actual_ticks':end['clock']-start,'no_awake_evaluation':True});c.close();raise SystemExit(0)
 after=evaluate('after_physical_awake',cases)
 emit({'stage':'summary','status':'completed','mode':a.mode,'actual_ticks':end['clock']-start,'A_recovered_original':sum(r['case_id']in acquired and r['exact_eos']for r in after),'conditioned_A_exact':len(conditioned_acquired),
       'B_exact':sum(r['family']=='B'and r['exact_eos']for r in after),'actual_final_awake':True})
c.close()
