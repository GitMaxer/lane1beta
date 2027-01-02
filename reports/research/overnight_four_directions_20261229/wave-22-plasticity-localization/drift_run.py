"""Actual matched local training, native existing freeze flags, W-only causal cross transplant."""
import argparse,collections,copy,hashlib,inspect,json,os,re,textwrap,time,types
from pathlib import Path
import torch
import ziwago.cortex.spiking_language as sl
from role_credit import setup,training
from role_scope import RoleScope
from lane_run import caseplan,query_one,same_source
from source_lane import Lane
from probe import clock,sha,PIN
from literal_ledger import snapshot,row_fingerprint
from actual import probe
from ziwago.organism.trainer_handoff import runtime_source_sha256

def state(c):
 h=c.life.hippo.episodic;l=c.spiking_language_loop;m=c.moe_cortex;s=m.synaptic_mesh;rows,version=snapshot(h)
 b=c.life.modulator_bundle(c)
 return dict(tick=clock(c),sll=int(l.total_updates),W=sha(l.w_projector),temporal_encoder=sha(l.temporal_encoder),mesh_vector_encoder=sha(l.mesh_vector_encoder),router=sha(m.w_router),zone_mesh=sha(s.zone_connection_weights),recurrent_mesh=sha(s.recurrent_connection_weights),population_state=sha(s.population_state),eligibility=sha(s.eligibility),recurrent_eligibility=sha(s.recurrent_eligibility),mesh_tick=s.last_tick_id,mesh_updates=s.total_updates,homeostasis=sha(m.homeostatic_expert_theta),hippo_context=sha(h._context_ema),chem={k:float(b[k]) for k in ('ach','ne','da','da_phasic','ht','f_mod')},owners_sha=hashlib.sha256(json.dumps([version,[(i,row_fingerprint(e)) for i,(_,e) in sorted(rows.items())]],ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),vocab_sha=hashlib.sha256(json.dumps(l.token_ids,separators=(',',':')).encode()).hexdigest())

def train_native(o,c,hf,owners,data,base,mode,arm,waves):
 h=c.life.hippo.episodic;l=c.spiking_language_loop;idx=RoleScope(c,h,hf,owners);lane=Lane(c,mode);old=lane.install();metrics=[]
 ref_flags={k:getattr(l,k) for k in ('representation_updates_enabled','mesh_synapse_updates_enabled','projector_updates_enabled')};flags=dict(representation_updates_enabled=arm not in ('rep_freeze','both_freeze'),mesh_synapse_updates_enabled=arm not in ('mesh_freeze','both_freeze'),projector_updates_enabled=arm!='projector_freeze')
 for k,v in flags.items():setattr(l,k,v)
 old_learn_token=l._learn_token
 if arm in ('temporal_freeze','mesh_encoder_freeze'):
  native=old_learn_token.__func__;ls=textwrap.dedent(inspect.getsource(native));field='temporal_encoder' if arm=='temporal_freeze' else 'mesh_vector_encoder';pat=r'if not freeze_representation:\n(\s+)self\.'+field+r'\.add_';ls,n=re.subn(pat,r'if not freeze_representation and not wave22_single_encoder_freeze:\n\1self.'+field+'.add_',ls);assert n==1
  nn=dict(native.__globals__,wave22_single_encoder_freeze=True);nn['_update_projector']=lambda *args,**kw:sl._update_projector(*args,**kw);exec(compile(ls,'<wave22-single-native-encoder-writer-scope>','exec'),nn);l._learn_token=types.MethodType(nn[native.__name__],l)
 f=training;s=textwrap.dedent(inspect.getsource(f));needle="pair=TokenizedDialogPair('role-credit-'+str(j),c.encode_text(r['source']),r['targets'][:-1]);l.learn=learn;sl._update_projector=upd";assert s.count(needle)==1
 s=s.replace(needle,"wave22_lane.observe(wave22_idx,r['source'],hist,clock(c)+1);assert wave22_lane.frame is not None;"+needle)
 needle2="n=len(updates);r=old(co,target,*args,**kw)";assert s.count(needle2)==1
 s=s.replace(needle2,needle2+";wave22_metrics.append(dict(wave=state['wave'],i=state['i'],pos=state['pos'],target=y,tick=clock(c),task_modulation=float(kw['task_modulation']),modulators={k:float(v) for k,v in (kw.get('modulators') or {}).items() if k in ('ach','ne','da','da_phasic','ht','f_mod')},loss_status=r.get('loss_status'),router_rows=r.get('router_rows_updated'),router_ticks=r.get('router_credit_ticks'),router_skipped=r.get('router_credit_skipped'),temporal_delta=r.get('temporal_encoder_applied_delta_norm'),mesh_encoder_delta=r.get('mesh_vector_encoder_applied_delta_norm'),mesh_delta=r.get('mesh_update_norm'),projector_delta=r.get('readout_applied_delta_norm'),mesh_credit_ticks=r.get('mesh_credit_event_ticks'),nmda_gain=r.get('mesh_recurrent_nmda_gain_mean'),apical_error=r.get('apical_error_norm_by_zone')))")
 ns=dict(f.__globals__,wave22_lane=lane,wave22_idx=idx,wave22_metrics=metrics);exec(compile(s,'<wave22-native-learning-scope>','exec'),ns)
 try:r=ns['training'](o,c,hf,data,base,'protected',waves)
 finally:
  c._language_token_components=old;l._learn_token=old_learn_token
  for k,v in ref_flags.items():setattr(l,k,v)
 r.update(lane_observations=lane.observations,lane_physical=lane.records,source_mode=mode,flags=flags,single_encoder_freeze=arm if arm in ('temporal_freeze','mesh_encoder_freeze') else None,native_learning=metrics)
 assert len(lane.observations)==2*waves
 if not flags['representation_updates_enabled']:
  assert all(z['router_rows']==0 and z['temporal_delta']==0 and z['mesh_encoder_delta']==0 for z in metrics if z['loss_status']=='scored')
 if not flags['mesh_synapse_updates_enabled']:assert all(z['mesh_delta']==0 for z in metrics if z['loss_status']=='scored')
 if arm=='temporal_freeze':assert all(z['temporal_delta']==0 for z in metrics if z['loss_status']=='scored')
 if arm=='mesh_encoder_freeze':assert all(z['mesh_encoder_delta']==0 for z in metrics if z['loss_status']=='scored')
 if not flags['projector_updates_enabled']:assert not r['updates'] and r['projector_before']==r['projector_after'] and all(z['projector_delta']==0 for z in metrics if z['loss_status']=='scored')
 return r

def donor_file(a,seed,arm):return a.dir/f'donor_{seed}_{arm}.pt',a.dir/f'donor_{seed}_{arm}.json'
def save_donor(a,c,st,seed,arm):
 p,j=donor_file(a,seed,arm);tmp=p.with_suffix('.tmp');W=c.spiking_language_loop.w_projector.detach().cpu().contiguous().clone();assert sha(W)==st['W'];torch.save(W,tmp);os.replace(tmp,p)
 z=dict(seed=seed,arm=arm,source=PIN,runtime_source_sha256=runtime_source_sha256(),owners_sha=st['owners_sha'],vocab_sha=st['vocab_sha'],shape=list(W.shape),dtype=str(W.dtype),W=st['W'],state=st);tmpj=j.with_suffix('.tmp');tmpj.write_text(json.dumps(z,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');os.replace(tmpj,j);return z

def await_donor(a,c,st,seed,arm):
 p,j=donor_file(a,seed,arm);deadline=time.monotonic()+240
 while not j.exists() and time.monotonic()<deadline:time.sleep(.5)
 if not j.exists():return None,None
 z=json.loads(j.read_text());assert z['seed']==seed and z['arm']==arm and z['source']==PIN and z['runtime_source_sha256']==runtime_source_sha256() and z['owners_sha']==st['owners_sha'] and z['vocab_sha']==st['vocab_sha']
 W=torch.load(p,map_location='cpu',weights_only=True);assert list(W.shape)==z['shape'] and str(W.dtype)==z['dtype'] and sha(W)==z['W'] and torch.isfinite(W).all();assert W.shape==c.spiking_language_loop.w_projector.shape;return W,z

def local_panel(o,c,hf,owners,data,positions,base,seed,donor):
 h=c.life.hippo.episodic;idx=RoleScope(c,h,hf,owners);rows=[];cases=caseplan(c,base,owners,data,seed)[:11]
 for i,case in enumerate(cases):
  g=[]
  for mode in ('off','factor'):
   q=query_one(o,c,hf,owners,positions,*case,mode,idx);q.update(i=i,donor=donor);g.append(q)
  assert same_source(g[0],g[1]) and g[0]['lease_owner']==g[1]['lease_owner'];rows.extend(g)
 print('donor panel',seed,donor,[(q['i'],q['source_mode'],q['decoder'],q['byte_complete']) for q in rows if q['kind']=='known'],flush=True)
 return rows

def verify_own(a,seed,arm,t,st):
 if arm not in ('off','factor'):return None
 prior=json.loads((a.lane_prior/f'lane_{seed}_{arm}.json').read_text())['result']
 assert t['projector_after']==prior['training']['projector_after']==st['W'] and st['tick']==prior['training_ticks'] and t['projector_before']==prior['training']['projector_before'],(seed,arm,t['projector_after'],prior['training']['projector_after'],st['tick'],prior['training_ticks'])
 return prior

def validate_state(now,ref,W):
 assert now['W']==W and all(now[k]==ref[k] for k in ref if k!='W'),[(k,now[k],ref[k]) for k in ref if k!='W' and now[k]!=ref[k]]

def evaluate(a):
 seed=a.seed;arm=a.arm;mode='off' if arm=='off' else 'factor';o,c,base,arc,hf,owners,data,positions,writer_ticks=setup(a,seed);h=c.life.hippo.episodic;l=c.spiking_language_loop;pre=state(c);b=clock(c);t=train_native(o,c,hf,owners,data,base,mode,arm,a.waves);tr_ticks=clock(c)-b;post=state(c);assert post['owners_sha']==pre['owners_sha'] and post['vocab_sha']==pre['vocab_sha'];prior=verify_own(a,seed,arm,t,post)
 meta=save_donor(a,c,post,seed,arm);own=l.w_projector.detach().cpu().clone();print('ready donor',seed,arm,post['W'],tr_ticks,flush=True)
 panels=[];allcontrols=[];missing=[]
 donors=list(dict.fromkeys([arm,'off','factor']))
 for donor in donors:
  if donor==arm:W=own;dm=meta
  else:W,dm=await_donor(a,c,post,seed,donor)
  if W is None:missing.append(donor);continue
  with torch.no_grad():l.w_projector.copy_(W)
  validate_state(state(c),post,dm['W']);rows=local_panel(o,c,hf,owners,data,positions,base,seed,donor)
  if donor==arm and prior is not None:
   for q in rows:
    if q['source_mode'] not in {x['source_mode'] for x in prior['after']}:continue
    x=next(z for z in prior['after'] if z['i']==q['i'] and z['source_mode']==q['source_mode']);assert q['decoder']==x['decoder'] and [d['full_logit_sha'] for d in q['distributions']]==[d['full_logit_sha'] for d in x['distributions']]
  controls=[]
  for x in base['cases']:
   for hist in ((),('outside weather',),('unrelated note','ambient silence','quiet background')):controls.append(probe(o,c,'emit ordered literal '+x['word'],x['alternative']+[c.eos_token_id],hist,False,max_tokens=5))
  validate_state(state(c),post,dm['W']);panels.append(dict(donor=donor,donor_sha=dm['W'],state=post['W'],queries=rows,controls=controls));allcontrols.extend(controls)
  if donor!=arm:del W
  with torch.no_grad():l.w_projector.copy_(own)
  validate_state(state(c),post,post['W'])
 return dict(seed=seed,arm=arm,mode=mode,base=base,owners=data,training=t,pre_state=pre,post_state=post,panels=panels,missing_donors=missing,training_ticks=clock(c),physical_ticks=base['physical_ticks']+writer_ticks+tr_ticks+sum(q['ticks'] for p in panels for q in p['queries']+p['controls']),sll=int(l.total_updates),verified_owners=len(owners),public_calls=base['public_calls']+sum(len(p['queries'])+len(p['controls']) for p in panels),teacher_calls=base['teacher_calls'],writer_ticks=writer_ticks,role_training_ticks=tr_ticks)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--role-prior',type=Path,required=True);p.add_argument('--lane-prior',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--arm',choices=('off','factor','rep_freeze','mesh_freeze','both_freeze','projector_freeze','temporal_freeze','mesh_encoder_freeze'),required=True);p.add_argument('--waves',type=int,default=4);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);r=evaluate(a);(a.dir/f'drift_{a.seed}_{a.arm}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
