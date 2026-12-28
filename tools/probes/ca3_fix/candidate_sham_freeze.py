"""Matched stock vs protected W update on actual balanced native A→B."""
import sys,runpy,functools,json
from pathlib import Path
import torch
import ziwago.cortex.spiking_language as sl
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256 as sha
from projector_guard import build_basis,residual,audit_scores
arm=sys.argv.pop(1); assert arm=='sham_freeze'
aux=Path(sys.argv.pop(1));experiment=Path(sys.argv.pop(1));native_trace=sys.argv.pop(1);driver=sys.argv.pop(1)
f=aux.open('x');phase={'wave':None,'rows':[],'basis':None,'before':None,'n_updates':0}
def emit(stage,**kw):
 print(json.dumps({'stage':stage,'arm':arm,'wave':phase['wave'],**kw},allow_nan=False),file=f,flush=True)
ou=sl._update_projector
@functools.wraps(ou)
def update(weights,features,error,gain,**kw):
 if phase['wave'] is None:return ou(weights,features,error,gain,**kw)
 if phase['wave']<=3:
  phase['rows'].append(features.detach().clone().cpu())
  return ou(weights,features,error,gain,**kw)
 assert phase['basis'] is not None
 x=features
 # Preserve upstream native error and all credit: only W write direction is changed.
 assert kw.get('optimizer','sgd')=='sgd' and float(kw.get('weight_decay',0.0))==0.0
 q=phase['basis'];v=residual(features,q)
 # Norm-matched sham: same native feature direction, scaled W-only step.
 original_gain=float(gain);scale=float(v.norm())/max(1e-12,float(features.norm()));gain=original_gain*scale
 result=ou(weights,x,error,gain,**kw);phase['n_updates']+=1
 emit('B_projector',original_norm=float(features.norm()),residual_norm=float(v.norm()),gain=float(gain),original_gain=original_gain,sham_scale=scale,error_norm=float(error.norm()),residual_old_basis_norm=float((q.T@v.detach().double().cpu()).norm()),applied=float(result[1]),raw=float(result[0]))
 return result
ot=Flat.train_wave_with_neuromodulator_reward
@functools.wraps(ot)
def train(self,pairs,wave_idx=1,*args,**kw):
 assert phase['wave'] is None
 phase['wave']=int(wave_idx)
 loop=self.spiking_language_loop;old_flags=(loop.representation_updates_enabled,loop.mesh_synapse_updates_enabled)
 def rep():
  m=self.moe_cortex.synaptic_mesh
  return {'E':sha(loop.mesh_vector_encoder),'T':sha(loop.temporal_encoder),'mesh':sha((m.zone_connection_weights,m.recurrent_connection_weights)),'router':sha(self.moe_cortex.w_router)}
 initial_rep=rep() if wave_idx==4 else None
 if wave_idx==4:loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
 try:
  if wave_idx==4:
   Q,s=build_basis(phase['rows']);phase['basis']=Q;phase['before']=audit_scores(self.spiking_language_loop.w_projector,Q)
   emit('B_start',prior_train_native_features=len(phase['rows']),dimension=int(Q.shape[0]),basis_rank=int(Q.shape[1]),singular_values=s.tolist(),basis_sha=sha(Q),projected_scores_sha=sha(phase['before']))
  result=ot(self,pairs,wave_idx,*args,**kw)
  if wave_idx==4:
   after=audit_scores(self.spiking_language_loop.w_projector,phase['basis']);delta=after-phase['before']
   emit('B_end',n_updates=phase['n_updates'],protected_score_l2=float(delta.norm()),protected_score_max_abs=float(delta.abs().max()),before_sha=sha(phase['before']),after_sha=sha(after),representation_before=initial_rep,representation_after=rep(),representation_exact=initial_rep==rep())
  return result
 finally:
  loop.representation_updates_enabled,loop.mesh_synapse_updates_enabled=old_flags
  phase['wave']=None
sl._update_projector=update;Flat.train_wave_with_neuromodulator_reward=train
# Source experiment wrapper selects native consistent transport; actual balanced native driver owns A gate.
sys.argv=[str(experiment),'consistent_balanced',native_trace,driver,*sys.argv[1:]]
try:runpy.run_path(str(experiment),run_name='__main__')
finally:
 f.close();sl._update_projector=ou;Flat.train_wave_with_neuromodulator_reward=ot
