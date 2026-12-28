"""Diagnostic 2×2 local high-zone-adenosine actuator restoration at exact acquired A owner.
Explicit high-zone-ado, process/global-pressure, and ACh boundary values
from prior high-pressure fixture, no forced sleep/threshold/weights.
"""
import argparse,json,random,tempfile,gzip,itertools,inspect,functools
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
    'high_values':{'zone_ado':.7,'process_s':.6,'global_ado':.6,'ach':.41},'arms':['restore_A1_gain/restore_neuron_ado_i bits'],'condition':'zone_ado only high throughout, original global pressure and ACh unchanged; local diagnostic fixed original starting low-zone actuator values'})

 # All arms actual high zone ado; no pressure or ACh change.
 ch.zone_ado.fill_(.7);condition=digest(c);assert fixed_now()==fixed and ch.is_awake
 cols=c.moe_cortex.columns;col_ids={id(col):i for i,col in enumerate(cols)};pyr_ids={id(col.pyr):i for i,col in enumerate(cols)}
 C=type(cols[0]);N=type(cols[0].pyr);c_orig=C.step;n_orig=N.step;nsig=inspect.signature(n_orig)
 for restore_A1,restore_local in itertools.product((0,1),repeat=2):
  code=f'{restore_A1}{restore_local}';assert digest(c)==condition
  emit({'stage':'condition','arm':code,'owner_sha':condition,'fixed_components_exact':True,'actual_zone_ado':ch.zone_ado.tolist(),'actual_ACh':float(ch.s.ach),'process_s':float(ch.process_s),'global_ado':float(ch.s.ado)})
  with ExternalEvaluationBackupCache() as cache:
   for case in cases:
    physical=[];contexts={}
    @functools.wraps(n_orig)
    def nstep(self,*args,**kwargs):
     if id(self) not in pyr_ids:return n_orig(self,*args,**kwargs)
     cid=pyr_ids[id(self)];bound=nsig.bind(self,*args,**kwargs);bound.apply_defaults();v=bound.arguments
     out=n_orig(self,*args,**kwargs)
     z=contexts[cid];z.update({'native_input_g_ampa_mean':float(v['g_ampa'].mean()),'native_input_g_nmda_mean':float(v['g_nmda'].mean()),
        'pre_reset_V_mean':float(out.v_s_pre_reset.mean()),'effective_theta_mean':float(out.theta_eff.mean()),'spikes':int(out.s.sum()),
        'raw_threshold_supra':int((out.v_s_pre_reset>out.theta_eff).sum())})
     physical.append(z.copy());return out
    @functools.wraps(c_orig)
    def cstep(self,*args,**kwargs):
     if id(self) not in col_ids:return c_orig(self,*args,**kwargs)
     cid=col_ids[id(self)];ctx=self._mod_ctx
     assert 'clock_tick'in ctx and 'a1_gain'in ctx
     original_gain=ctx['a1_gain'];original_ado=self.pyr.ado_i.detach().clone()
     fixed_ado=float(zone[cid]);fixed_gain=1/(1+(fixed_ado/.35)**2)
     if restore_A1:ctx['a1_gain']=fixed_gain
     if restore_local:self.pyr.ado_i.fill_(fixed_ado)
     contexts[cid]={'column':cid,'tick':int(ctx['clock_tick']),'phase':ch.phase,'actual_phys_zone_ado':float(ch.zone_ado[cid]),
       'original_A1_gain':float(original_gain),'used_A1_gain':float(ctx['a1_gain']),'original_local_ado':float(original_ado.mean()),'used_local_ado':float(self.pyr.ado_i.mean())}
     try:return c_orig(self,*args,**kwargs)
     finally:
      ctx['a1_gain']=original_gain
      self.pyr.ado_i.copy_(original_ado)
      contexts.pop(cid,None)
    C.step=cstep;N.step=nstep
    try:r=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3)
    finally:C.step=c_orig;N.step=n_orig
    assert digest(c)==condition and fixed_now()==fixed and not contexts
    emit({'stage':'actual_case','arm':code,'case':case.key,'result':r,'native_neuron_receipts':physical,'exact_owner_restore':True})
 ch.zone_ado.copy_(zone)
 assert digest(c)==baseline
emit({'stage':'summary','status':'completed','exact_baseline_restore':True,'scope':'research local actuator diagnostic, actual high zone adenosine and original global/ACh, no source/policy changes'})
c.close()
