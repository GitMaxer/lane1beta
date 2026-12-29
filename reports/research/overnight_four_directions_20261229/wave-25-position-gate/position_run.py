"""Actual protected local mesh-vector encoder credit from qualified native anchor populations."""
import argparse,collections,copy,inspect,json,textwrap,types
from pathlib import Path
import torch
import ziwago.cortex.spiking_language as sl
from role_credit import setup
from fresh_lane import NAMES,HIST
from actual import probe
from lane_run import panel
from drift_run import state,train_native
from probe import clock,sha,PIN
from source_lane import Lane
from role_scope import RoleScope
from role_credit import training
from encoder_guard import basis
from position_guard import direction
from ziwago.organism.trainer_handoff import runtime_source_sha256

def capture(o,c,base,seed):
 f=probe;s=textwrap.dedent(inspect.getsource(f));needle='features=vals(l.last_features),features_sha=sha(l.last_features),state=state(c)';assert s.count(needle)==1
 s=s.replace(needle,'features=vals(l.last_features),features_sha=sha(l.last_features),mesh_population_ticks=l.last_mesh_population_ticks.detach().float().tolist(),actual_mesh_winners=int(l.last_mesh_winner_count),state=state(c)')
 ns=dict(f.__globals__);exec(compile(s,'<wave24-actual-anchor-population-receipt>','exec'),ns);rows=[];pops=[];l=c.spiking_language_loop;w0=sha(l.w_projector);t0=clock(c)
 for x in base['cases']:
  q=ns['probe'](o,c,'emit ordered literal '+x['word'],x['alternative']+[c.eos_token_id],[],True)
  for z in q['rows']:
   v=torch.as_tensor(z['mesh_population_ticks'],dtype=torch.float32);assert v.ndim==2 and v.shape[1]==l.mesh_vector_encoder.shape[0] and torch.isfinite(v).all()
   if z['actual_mesh_winners']>0:pops.append(v)
  rows.append(q)
 assert clock(c)==t0 and sha(l.w_projector)==w0 and pops
 x=torch.cat(pops,dim=0);B,sv=basis(x);return dict(rows=rows,anchor_population=x.tolist(),rank=len(B),nonzero_rows=int((x.norm(dim=1)>1e-8).sum()),basis_sha=sha(B),singular_values=sv.tolist()),B

def setup_protected(a,seed):
 f=setup;s=textwrap.dedent(inspect.getsource(f));needle="arc=json.loads((a.role_prior/f'role_{seed}.json').read_text())['result'];assert same(base,arc['base'])";assert s.count(needle)==1
 s=s.replace(needle,"arc=json.loads((a.role_prior/f'role_{seed}.json').read_text())['result'] if seed!=192 else json.loads((a.lane_prior/'lane_192_off.json').read_text())['result'];assert same(base,arc['base']) and all(q['complete'] for q in base['free']);anchor,B=wave24_capture(o,c,base,seed)")
 s=s.replace("clock(c)==arc['training_ticks']","clock(c)==(arc['training_ticks'] if seed!=192 else arc['base']['training_ticks']+arc['writer_ticks'])")
 s=s.replace("return o,c,base,arc,hf,owners,data,positions,clock(c)-start","return o,c,base,arc,hf,owners,data,positions,clock(c)-start,anchor,B")
 ns=dict(f.__globals__,wave24_capture=capture);exec(compile(s,'<wave24-qualified-bank-anchor-capture>','exec'),ns);return ns['setup'](a,seed)

def training_guard(o,c,hf,owners,data,base,B,mode,waves,cap=1.):
 l=c.spiking_language_loop;h=c.life.hippo.episodic;idx=RoleScope(c,h,hf,owners);lane=Lane(c,'factor');old_components=lane.install();old_token=l._learn_token;rec=[];applied=[];meta={}
 def project(U,mods,onset,target):
  a=float(mods['ach']);y,r=direction(U,B,mode,bool(onset),int(target),int(c.eos_token_id));r.update(tick=clock(c));rec.append(r);return y
 def measure(before,after):
  b=B.to(dtype=torch.float64,device=before.device);d=(after-before).double();applied.append(dict(tick=clock(c),actual_delta_norm=float(d.norm()),actual_anchor_delta=float((b@d).norm()),actual_anchor_relative=float((b@d).norm())/max(1e-12,float((b@before.double()).norm())),before_sha=sha(before),after_sha=sha(after)))
 f=old_token.__func__;s=textwrap.dedent(inspect.getsource(f));needle='mesh_vector_encoder_update = mesh_vector_encoder_update / float(self.temporal_bins)';assert s.count(needle)==1
 # Native local credit already computed. Only the real local encoder writer direction is changed.
 line=next(v for v in s.splitlines() if needle in v);indent=line[:len(line)-len(line.lstrip())];s=s.replace(needle,needle+'\n'+indent+'if not freeze_representation:mesh_vector_encoder_update=wave24_project(mesh_vector_encoder_update,modulators or {},cortical_out.language_onset,target_token)')
 needle2='mesh_vector_encoder_applied_delta_norm = float(';assert s.count(needle2)==1;line=next(v for v in s.splitlines() if needle2 in v);indent=line[:len(line)-len(line.lstrip())];s=s.replace(needle2,'wave24_measure(mesh_vector_encoder_before,self.mesh_vector_encoder)\n'+indent+needle2)
 ns=dict(f.__globals__,wave24_project=project,wave24_measure=measure);ns['_update_projector']=lambda *args,**kw:sl._update_projector(*args,**kw);exec(compile(s,'<wave24-protected-native-encoder-writer>','exec'),ns);l._learn_token=types.MethodType(ns[f.__name__],l)
 f=training;s=textwrap.dedent(inspect.getsource(f));needle="pair=TokenizedDialogPair('role-credit-'+str(j),c.encode_text(r['source']),r['targets'][:-1]);l.learn=learn;sl._update_projector=upd";assert s.count(needle)==1;s=s.replace(needle,"wave24_lane.observe(wave24_idx,r['source'],hist,clock(c)+1);assert wave24_lane.frame is not None;"+needle)
 needle2="n=len(updates);r=old(co,target,*args,**kw)";assert s.count(needle2)==1;native=[];s=s.replace(needle2,needle2+";wave24_native.append(dict(wave=state['wave'],i=state['i'],pos=state['pos'],target=y,tick=clock(c),modulators={k:float(v) for k,v in (kw.get('modulators') or {}).items() if k in ('ach','ne','da','da_phasic','ht','f_mod')},loss_status=r.get('loss_status'),temporal_delta=r.get('temporal_encoder_applied_delta_norm'),mesh_encoder_delta=r.get('mesh_vector_encoder_applied_delta_norm'),mesh_delta=r.get('mesh_update_norm'),projector_delta=r.get('readout_applied_delta_norm'),router_rows=r.get('router_rows_updated'),apical_error=r.get('apical_error_norm_by_zone')))")
 ns=dict(f.__globals__,wave24_lane=lane,wave24_idx=idx,wave24_native=native);exec(compile(s,'<wave24-native-protected-teacher>','exec'),ns)
 try:r=ns['training'](o,c,hf,data,base,'protected',waves)
 finally:c._language_token_components=old_components;l._learn_token=old_token
 assert len(rec)==len(applied)==len(r['updates'])==sum(z['sll'] for z in r['lessons'])
 r.update(encoder_directions=rec,encoder_applied=applied,native_learning=native,lane_observations=lane.observations,lane_physical=lane.records);return r

def evaluate(a):
 seed=a.seed;mode=a.mode;o,c,base,arc,hf,owners,data,positions,writer_ticks,anchor,B=setup_protected(a,seed);h=c.life.hippo.episodic;l=c.spiking_language_loop;pre=state(c);old_encoder=l.mesh_vector_encoder.detach().clone();before=panel(o,c,hf,owners,data,positions,base,seed,['off','factor'],'before');b=clock(c);t=training_guard(o,c,hf,owners,data,base,B,mode,4,a.cap);tr_ticks=clock(c)-b;post=state(c);assert post['owners_sha']==pre['owners_sha'];aold=torch.tensor(anchor['anchor_population'],dtype=torch.float64);drift=(l.mesh_vector_encoder-old_encoder).double();anchor_drift=dict(actual_matrix_delta=float(drift.norm()),old_population_map_delta=float((aold@drift).norm()),old_population_map_relative=float((aold@drift).norm())/max(1e-12,float((aold@old_encoder.double()).norm())),selected_basis_delta=float((B@drift).norm()))
 after=panel(o,c,hf,owners,data,positions,base,seed,['off','factor'],'after');controls=[]
 for x in base['cases']:
  for hist in ((),('outside weather',),('unrelated note','ambient silence','quiet background')):controls.append(probe(o,c,'emit ordered literal '+x['word'],x['alternative']+[c.eos_token_id],hist,False,max_tokens=5))
 return dict(seed=seed,mode=mode,cap=a.cap,base=base,owners=data,before=before,after=after,controls=controls,training=t,anchor=anchor,anchor_drift=anchor_drift,pre_state=pre,post_state=post,training_ticks=clock(c),physical_ticks=base['physical_ticks']+writer_ticks+tr_ticks+sum(q['ticks'] for q in before+after+controls+anchor['rows']),sll=int(l.total_updates),verified_owners=len(owners),public_calls=base['public_calls']+len(before)+len(after)+len(controls),teacher_calls=base['teacher_calls']+len(anchor['rows']),writer_ticks=writer_ticks,role_training_ticks=tr_ticks)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--role-prior',type=Path,required=True);p.add_argument('--lane-prior',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--mode',choices=('onset_only','continuation_only','eos_only','content_only'),required=True);p.add_argument('--cap',type=float,default=1.);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);r=evaluate(a);(a.dir/f'position_{a.seed}_{a.mode}{"_cap"+str(a.cap).replace(".","p") if a.cap!=1. else ""}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
