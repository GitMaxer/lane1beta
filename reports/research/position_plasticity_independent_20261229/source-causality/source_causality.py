"""Read-only full factorial of actual context source presence before physical input mix."""
import argparse,hashlib,json,math,types
from pathlib import Path
import torch
from probe import clock,sha
from drift_run import state
from direction_credit import run as historical_run
from online_eligibility import run as online_run
from independent_run import edit
from absolute_onset import rng,score,EOS,HIST,numeric_probe,frozen
from trajectory_alignment import distance,clone
from ziwago.organism.flat import ExternalEvaluationBackupCache
from ziwago.cognition.language.speech_trace import grounded_zone_trace

NAMES=('episodic','tdr','ca3')
def gate(mask,ep,tdr,ca3):
 assert type(mask) is int and 0<=mask<8
 return tuple(torch.zeros_like(x) if mask&(1<<i) else x for i,x in enumerate((ep,tdr,ca3)))
def support_cmp(a,b):
 if a['active'].shape!=b['active'].shape:return dict(same_tick_geometry=False)
 A,B=a['active'],b['active'];both=A&B;union=A|B;na=int(A.sum());nb=int(B.sum());n=int(both.sum());u=int(union.sum())
 ca=a['aff'][both];cb=b['aff'][both];d=distance(ca,cb) if n else None
 return dict(same_tick_geometry=True,active_a=na,active_b=nb,shared=n,union=u,jaccard=n/u if u else None,common_afferent=d,winner_mass=distance(a['mass'],b['mass']),field=distance(a['field'],b['field']),read=distance(a['read'],b['read']),input=distance(a['input'],b['input']))
def safe_digest(x):
 # Context owner/provenance telemetry is metadata; no raw user content exported.
 return hashlib.sha256(json.dumps(x,sort_keys=True,default=str,separators=(',',':')).encode()).hexdigest()
class Obs:
 def __init__(self,boundary):self.boundary=boundary;self.mask=0;self.extra=0;self.train={};self.baseline={};self.trials=[];self.active=None;self.latest=None
 def install(self,c):
  self.c=c;loop=c.spiking_language_loop;orig=c._language_token_components;pending={}
  def apply(ep,tdr,ca3):
   args=(ep,tdr,ca3);out=gate(self.mask,*args);pending['raw']={n:dict(norm=float(x.norm()),sha=sha(x)) for n,x in zip(NAMES,args)};pending['effective']={n:dict(norm=float(x.norm()),sha=sha(x)) for n,x in zip(NAMES,out)};return out
  src=edit(orig.__func__,[("context_norms = {\n        \"readout\": float(readout_context.norm()),","episodic_context, tdr_context, apical_context = apply_source_gates(episodic_context,tdr_context,apical_context)\n    context_norms = {\n        \"readout\": float(readout_context.norm()),")],"physical-cue-gate",dict(apply_source_gates=apply));native=types.MethodType(src,c)
  def wrapped(q,prefix,pos,*args,**kw):
   pending.clear();r=native(q,prefix,pos,*args,**kw);d,out,_,ids=r;lg=d.get('mesh_decoder',d.get('spiking'));read=clone(loop.decoder_input(loop.last_features));assert sha(read@loop.w_projector)==sha(lg);frames=tuple(out.zone_event_frames);aff=torch.stack([clone(f.zone_afferents[:,0,:]) for f in frames]);mass=[];active=torch.zeros(len(frames),loop.moe_cortex.n_columns,dtype=torch.bool)
   for tick,f in enumerate(frames):
    z=f.mesh_final_source[0].long();x=f.mesh_activity[0];m=x.new_zeros(loop.moe_cortex.n_columns);m.scatter_add_(0,z.clamp_min(0),x*(z>=0));mass.append(m);active[tick,list(f.active_zone_ids)]=True
   field=grounded_zone_trace(frames,n_zones=loop.moe_cortex.n_columns,width=64,bins=loop.temporal_bins,expected_population=loop.mesh_population_size)
   meta=c._last_mesh_context;owner_meta=getattr(c,'_last_pool_c_meta',{}) or {};obs=dict(pos=int(pos),prefix=list(prefix),out_id=id(out),read=read,input=clone(out.presented_input),field=clone(field),aff=aff,mass=torch.stack(mass),active=active,logit_sha=sha(lg),tick_ids=[int(f.tick_id) for f in frames],fresh=bool(loop.last_spike_nonzero),winners=int(loop.last_mesh_winner_count),spikes=int(loop.last_zonal_spike_count),raw=pending['raw'].copy(),effective=pending['effective'].copy(),ca3_trace_status=meta.get('ca3_trace_status'),ca3_swr_status=meta.get('ca3_swr_status'),ca3_cue_available=meta.get('ca3_cue_available'),ca3_pole_idx=meta.get('ca3_pole_idx'),ca3_resonance=float(meta.get('ca3_resonance',0) or 0),ca3_match_resonance=float(meta.get('ca3_match_resonance',0) or 0),episode_status=meta.get('episodic_status'),episode_provenance_sha=safe_digest(meta.get('episodic_mesh_provenance')),recall_provenance_sha=safe_digest({k:owner_meta.get(k) for k in ('recalled_episode_ids','mesh_source_episode_ids','recall_scores')}))
   self.latest=obs
   if self.active is not None:self.active.append(obs)
   return r
  c._language_token_components=wrapped;self.orig=orig
 def train_event(self,l,co,target,st):
  o=self.latest;assert o is not None and o['out_id']==id(co) and o['pos']==st['pos'] and sha(o['read'])==sha(st['current']);
  if st['wave']==self.boundary+1:self.train[(st['i'],st['pos'])]=dict(o,target=int(target))
 def begin(self,wave,i,h,teacher):self.active=[] if wave==self.boundary+1 else None
 def end(self,wave,i,h,teacher,q):
  if self.active is None:return
  self.record(0,i,h,teacher,q,self.active);self.active=None
 def record(self,mask,i,h,teacher,q,obs):
  assert len(obs)==len(q['rows']);out=[]
  for o,r in zip(obs,q['rows']):
   assert (o['pos'],o['prefix'],o['logit_sha'],sha(o['read']))==(r['pos'],r['prefix'],r['logit_sha'],r['read_sha'])
   for j,n in enumerate(NAMES):
    if mask&(1<<j):assert o['effective'][n]['norm']==0.
    else:assert o['raw'][n]==o['effective'][n]
   key=(i,h,teacher,r['pos']);scalar={k:v for k,v in o.items() if k not in ('out_id','read','input','field','aff','mass','active')};scalar.update(read_sha=sha(o['read']),input_sha=sha(o['input']),field_sha=sha(o['field']),active_sha=sha(o['active']),mass_sha=sha(o['mass']),active_by_tick=[torch.nonzero(v).flatten().tolist() for v in o['active']],zone_mass=[float(x) for x in o['mass'].sum(0)],score={k:v for k,v in r.items() if k!='read'})
   if mask==0:self.baseline[key]=o
   else:
    ref=self.baseline.get(key)
    if ref is not None and ref['prefix']==o['prefix']:scalar['baseline_physical_cmp']=support_cmp(ref,o)
    elif r['correct_prefix'] and (i,h,True,r['pos']) in self.baseline:scalar['baseline_physical_cmp']=support_cmp(self.baseline[(i,h,True,r['pos'])],o)
   if teacher and r['correct_prefix']:
    train=self.train[(i,r['pos'])];assert train['target']==r['target'] and train['prefix']==r['prefix'];scalar['actual_train_cmp']=support_cmp(train,o);scalar['train_read_sha']=sha(train['read']);scalar['train_tick_ids']=train['tick_ids'];scalar['train_raw']=train['raw'];scalar['train_ca3_trace_status']=train['ca3_trace_status'];scalar['train_ca3_swr_status']=train['ca3_swr_status'];scalar['train_episode_status']=train['episode_status']
   out.append(scalar)
  self.trials.append(dict(mask=mask,i=i,history=h,teacher=teacher,decisions=q['decisions'],complete=q['complete'],ticks=q['ticks'],rows=out))
 def final(self,o,c,cases,prompts,wave):
  if wave!=self.boundary+1:return
  assert len(self.trials)==12 and len(self.train)==7;pre=state(c);rr=rng();self.W_sha=pre['W']
  with ExternalEvaluationBackupCache() as cache:
   p=edit(numeric_probe(),[("with c.evaluation_context():","with c.evaluation_context(external_backup_cache=probe_cache):")],"cached-source-factorial",dict(probe_cache=cache))
   for mask in range(1,8):
    self.mask=mask
    for i,case in enumerate(cases):
     for h,hist in enumerate(HIST):
      for teacher in (False,True):
       self.active=[];q=frozen(o,c,prompts[i],case['alternative']+[EOS],hist,teacher,p);self.record(mask,i,h,teacher,q,self.active);self.active=None;self.extra+=q['ticks'];assert state(c)==pre and rng()==rr
    print('factorial',mask,'free',sum(x['complete'] for x in self.trials if x['mask']==mask and not x['teacher']),'ticks',self.extra,flush=True)
   self.cache=dict(hits=cache.hits,misses=cache.misses,bytes_written=cache.bytes_written)
  self.mask=0;assert state(c)==pre and rng()==rr

def run(a):
 obs=Obs(a.boundary)
 f=edit(historical_run,[("o,c=oldsetup(a,seed);capture.update(initial=state(c),rng=rng(),contract=Contract(c.spiking_language_loop,c));return o,c","o,c=oldsetup(a,seed);obs_install(c);capture.update(initial=state(c),rng=rng(),contract=Contract(c.spiking_language_loop,c));return o,c"),("ctr=capture['contract'];ctr.begin(l,co,int(target),st,cases);r=fn(co,target,*args,**kw)","ctr=capture['contract'];ctr.begin(l,co,int(target),st,cases);obs_train(l,co,target,st);r=fn(co,target,*args,**kw)"),("q=frozen(o,c,prompts[i],cases[i]['alternative']+[EOS],hist,teacher,p);q.update(i=i,history_index=j);qs.append(q)","obs_begin(wave,i,j,teacher);q=frozen(o,c,prompts[i],cases[i]['alternative']+[EOS],hist,teacher,p);obs_end(wave,i,j,teacher,q);q.update(i=i,history_index=j);qs.append(q)"),("print('direction snapshot',a.seed,a.boundary,a.mode,wave,'complete',sum(q['complete'] for q in qs if not q['teacher']),flush=True)","obs_final(o,c,cases,prompts,wave);print('direction snapshot',a.seed,a.boundary,a.mode,wave,'complete',sum(q['complete'] for q in qs if not q['teacher']),flush=True)")],"source-factorial-observer",dict(obs_install=obs.install,obs_train=obs.train_event,obs_begin=obs.begin,obs_end=obs.end,obs_final=obs.final))
 of=edit(online_run,[],"online-source-factorial",dict(historical_run=f));raw=of(a);prior=json.loads((a.online/f'{a.seed}_{a.boundary}_direction.json').read_text());normalized=json.loads(json.dumps(raw,allow_nan=False));assert normalized==prior,'exact prior native online receipt mismatch';assert obs.W_sha==raw['snapshots'][-1]['state']['W'];assert len(obs.trials)==96
 return dict(seed=a.seed,boundary=a.boundary,source=raw['source'],source_digest=raw['source_digest'],exact_prior_receipt=True,prior_sha256=hashlib.sha256((a.online/f'{a.seed}_{a.boundary}_direction.json').read_bytes()).hexdigest(),native_W_sha=obs.W_sha,train_keys=[dict(case=i,pos=p,read_sha=sha(v['read']),target=v['target'],raw=v['raw'],ca3_trace_status=v['ca3_trace_status'],ca3_swr_status=v['ca3_swr_status'],episode_status=v['episode_status']) for (i,p),v in sorted(obs.train.items())],masks=dict(episodic=1,tdr=2,ca3=4),trials=obs.trials,native_replay_ticks=raw['physical_ticks'],extra_factorial_ticks=obs.extra,physical_ticks=raw['physical_ticks']+obs.extra,SLL=raw['scored'],cache=obs.cache)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--online',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=(302,304),required=True);p.add_argument('--boundary',type=int,choices=(2,8),required=True);a=p.parse_args();a.mode='direction'
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a.assets=a.assets.resolve();a.raw=a.raw.resolve();a.prior=a.prior.resolve();a.online=a.online.resolve();a.out=a.out.resolve();a.dir=a.raw
 r=run(a);f=a.out/f'{a.seed}_{a.boundary}.json';f.write_text(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.boundary,r['physical_ticks'],r['SLL'],hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
