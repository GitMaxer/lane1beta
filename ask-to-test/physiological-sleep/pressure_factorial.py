"""Chemistry-only 2×2×2 access test at acquired exact A owner.
Explicit high-zone-ado, process/global-pressure, and ACh boundary values
from prior high-pressure fixture, no forced sleep/threshold/weights.
"""
import argparse,json,random,tempfile,gzip,itertools
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism_core import ZiwagoOrganism
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from tools.probes.native_full_vocab_retention import panel,free,check_vocab
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--anchor',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(1);random.seed(137);np.random.seed(137);torch.manual_seed(137)
def emit(x):print(json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
def digest(c):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
ref=[json.loads(l)for l in gzip.open(a.reference,'rt')]
expected=next(r['before']for r in ref if r['stage']=='isolated_native_SWR'and r['arm']=='read-only'and r['window']==0)
acquired={r['case_id']for r in next(r['rows']for r in ref if r['stage']=='after_A_fit')if r['family']=='A'and r['exact_eos']}
assert len(acquired)==6
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=137,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));c.spiking_language_loop.ensure_tokens(ids)
cases,_=panel(c,size='tiny');cases=[r for r in cases if r.family=='A']
with tempfile.TemporaryDirectory(prefix='pressure_factorial_')as tmp:
 with patch('ziwago.organism_core.ZiwagoPureSynapticDialogueOrganismV14',return_value=c):
  w=ZiwagoOrganism(root=a.assets,seed=137,workers=1,cpu_threads=1,knowledge_dir=Path(tmp),integration_config=c.life.cfg,auto_load_checkpoint=False)
 c.load_runtime_state(torch.load(a.anchor,map_location='cpu',weights_only=True),remove_missing_attributes=True)
 loop=c.spiking_language_loop;h=c.life.hippo.episodic;mesh=c.moe_cortex.synaptic_mesh;ch=c.chemistry;life=c.life
 check_vocab(c,ids);assert digest(c)==expected['full_sha'] and data_sha256(loop.w_projector)==expected['W_sha']and c.chemistry.is_awake
 baseline=digest(c)
 fixed={'W':data_sha256(loop.w_projector),'E':data_sha256(loop.mesh_vector_encoder),'T':data_sha256(loop.temporal_encoder),
        'mesh':data_sha256((mesh.zone_connection_weights,mesh.recurrent_connection_weights)),
        'core_weights':data_sha256([[(getattr(col,k).w_slow,getattr(col,k).w_fast,getattr(col,k).mask)for k in('w_ff','w_rec','w_fb')]for col in c.moe_cortex.columns]),
        'bank':data_sha256(h.episodes)}
 def fixed_now():
  return {'W':data_sha256(loop.w_projector),'E':data_sha256(loop.mesh_vector_encoder),'T':data_sha256(loop.temporal_encoder),
        'mesh':data_sha256((mesh.zone_connection_weights,mesh.recurrent_connection_weights)),
        'core_weights':data_sha256([[(getattr(col,k).w_slow,getattr(col,k).w_fast,getattr(col,k).mask)for k in('w_ff','w_rec','w_fb')]for col in c.moe_cortex.columns]),
        'bank':data_sha256(h.episodes)}
 zone=ch.zone_ado.detach().clone();ach=float(ch.s.ach);proc=float(ch.process_s);ado=float(ch.s.ado)
 emit({'stage':'start','source_commit':'5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f','runtime_source_sha':runtime_source_sha256(),'seed':137,
    'baseline_owner_sha':baseline,'fixed_components':fixed,'baseline_zone_ado':zone.tolist(),'baseline_ach':ach,'baseline_process':proc,'baseline_global_ado':ado,
    'high_values':{'zone_ado':.7,'process_s':.6,'global_ado':.6,'ach':.41},'arms':['zone/process/ach bits']})
 for zz,pp,aa in itertools.product((0,1),repeat=3):
  code=f'{zz}{pp}{aa}'
  ch.zone_ado.copy_(zone)
  if zz:ch.zone_ado.fill_(.7)
  ch.s.ach=.41 if aa else ach;ch.process_s=.6 if pp else proc;ch.s.ado=.6 if pp else ado
  condition=digest(c);assert fixed_now()==fixed and ch.is_awake
  emit({'stage':'condition','arm':code,'owner_sha':condition,'fixed_components_exact':True,'actual_zone_ado':ch.zone_ado.tolist(),'actual_ACh':float(ch.s.ach),'process_s':float(ch.process_s),'global_ado':float(ch.s.ado)})
  with ExternalEvaluationBackupCache() as cache:
   for case in cases:
    frames=[];orig=life.tick;had='tick'in vars(life);prior=vars(life).get('tick')
    def tick(*args,**kwargs):
     before=int(ch.tick);phase=ch.phase;out=orig(*args,**kwargs)
     assert int(ch.tick)==before+1
     frames.append({'tick':int(ch.tick),'phase_before':phase,'phase_after':ch.phase,'ach':float(ch.s.ach),'process_s':float(ch.process_s),'global_ado':float(ch.s.ado),
      'zone_ado_mean':float(ch.zone_ado.mean()),'min_ATP':float(ch.zone_atp.min()),'spikes':int(out.combined_spikes.sum())})
     return out
    # free() internally wraps the actual presentation windows and fully restores native owner.
    life.tick=tick
    try:r=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3)
    finally:
     if had:life.tick=prior
     elif 'tick'in vars(life):del life.tick
    assert digest(c)==condition and fixed_now()==fixed
    assert len(frames)==r['physical_ticks']
    emit({'stage':'actual_case','arm':code,'case':case.key,'result':r,'actual_ticks':frames,'exact_owner_restore':True})
  ch.zone_ado.copy_(zone);ch.s.ach=ach;ch.process_s=proc;ch.s.ado=ado
  assert digest(c)==baseline
emit({'stage':'summary','status':'completed','exact_baseline_restore':True,'scope':'engineered chemistry retrieval access only; no sleep requested or learned weights changed'})
c.close()
