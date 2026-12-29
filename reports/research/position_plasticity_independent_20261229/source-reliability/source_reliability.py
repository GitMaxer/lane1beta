"""Read-only bounded source-mix gain and authenticated original-pole CA3 diagnostic."""
import argparse,hashlib,json,math,types
from pathlib import Path
import torch
import torch.nn.functional as F
from probe import clock,sha
from drift_run import state
from direction_credit import run as historical_run
from online_eligibility import run as online_run
from independent_run import edit
from absolute_onset import rng,score,EOS,HIST,numeric_probe,frozen
from trajectory_alignment import clone,distance
from source_causality import safe_digest
from ziwago.organism.flat import ExternalEvaluationBackupCache

POLICIES=('native','hard0','joint025','joint050','joint075','availability','redundancy','owner','owner_availability')
def cue_weights(policy,ep,tdr,ca3):
 if policy in ('native','owner'):return (1.,1.)
 if policy=='hard0':return (0.,0.)
 if policy.startswith('joint'):return (float(policy[-3:])/100.,)*2
 if policy in ('availability','owner_availability'):
  w=1.-.75*min(1.,max(0.,float(ca3.norm())));return w,w
 assert policy=='redundancy'
 result=[]
 for x,y in ((ep,tdr),(tdr,ep)):
  if float(x.norm())<=1e-12:result.append(1.);continue
  overlaps=[]
  for z in (y,ca3):
   if float(z.norm())>1e-12:overlaps.append(max(0.,min(1.,float(F.cosine_similarity(x,z,dim=0)))))
  result.append(1./(1.+sum(overlaps)))
 return tuple(result)
def weighted_mix(q,base,ro,ep,tdr,ca3,weights):
 assert len(weights)==2 and all(0<=w<=1 for w in weights);terms=[F.normalize(v.to(q),p=2,dim=0) for v in base];inputs=list(base)
 for v,w in ((ro,1.),(ep,weights[0]),(tdr,weights[1])):
  if w>0. and float(v.norm())>0.:
   x=F.normalize(v.to(q),p=2,dim=0);terms.append(x if w==1. else x*w);inputs.append(v if w==1. else v*w)
 base_state=torch.stack(terms,dim=0).sum(dim=0);mesh=F.normalize(base_state+ca3.to(q),p=2,dim=0);all_inputs=inputs+[ca3] if float(ca3.norm())>0. else inputs
 return base_state,mesh,all_inputs

def rank_poles(attr,q):
 if not len(attr):return []
 v=attr@F.normalize(q.detach().float(),p=2,dim=0);vs,ix=torch.topk(v,min(3,len(v)));return [[int(i),float(s)] for i,s in zip(ix,vs)]
def admission_reason(native_ctx,prep,ranking,attr,ro):
 if not isinstance(native_ctx,dict) or native_ctx.get('trace_status')!='below_resonance_threshold':return 'native_not_rejected'
 if prep is None or len(prep['poles'])!=1 or len(prep['selected'])!=1 or prep['selected'][0]<0:return 'no_unique_original_native_selection'
 i=prep['selected'][0]
 if i>=len(attr) or sha(attr[i])!=prep['pole_sha'][0]:return 'original_pole_mismatch'
 if not ranking or ranking[0][0]!=i:return 'transformed_top_changed'
 if ranking[0][1]<.90:return 'low_transformed_similarity'
 if len(ranking)>1 and ranking[0][1]-ranking[1][1]<.02:return 'ambiguous_transformed_ranking'
 j,r=ro.resolve_episode_pole(prep['poles'][0]);
 if j!=i or not math.isfinite(r):return 'original_resolver_rejected'
 if ro.episode_trace_status(i)!='unique' or not ro.episode_trace(i):return 'original_trace_not_unique'
 return 'eligible_original_owner'

class Obs:
 def __init__(self,boundary):self.boundary=boundary;self.policy='native';self.extra=0;self.train={};self.trials=[];self.baseline={};self.active=None;self.latest=None;self.prep=None;self.apical=None
 def install(self,c):
  self.c=c;loop=c.spiking_language_loop;orig=c._language_token_components;prep_fn=c._prepare_language_query;apical_fn=c._language_apical_context;pending={}
  def prep(*args,**kw):
   r=prep_fn(*args,**kw);q,poles,_=r;ro=c.dendritic_plateau_readout;self.prep=dict(poles=[clone(x) for x in poles],selected=list(getattr(c,'last_selected_ca3_pole_indices',[])),pole_sha=[sha(x) for x in poles],chosen_sha=sha(q),chosen_ranking=rank_poles(ro.w_ca3_attractors,q));return r
  def apical(q):
   ro=c.dendritic_plateau_readout;attr=ro.w_ca3_attractors;actual=apical_fn(q);rank=rank_poles(attr,q);reason=admission_reason(actual,self.prep,rank,attr,ro);native_status=actual.get('trace_status') if actual else None;native_r=actual.get('resonance') if actual else None;result=actual;admit=False
   if self.policy in ('owner','owner_availability') and reason=='eligible_original_owner':
    p=self.prep['poles'][0];ctx=apical_fn(p);assert ctx['pole_idx']==self.prep['selected'][0] and ctx['trace_status']=='unique' and ctx['trace'];result=dict(ctx, resonance=min(float(ctx['resonance']),rank[0][1]));admit=True
   self.apical=dict(native_status=native_status,native_resonance=native_r,native_pole=actual.get('pole_idx') if actual else None,threshold=float(ro.apical_min_resonance),syntax_ranking=rank,prep=dict(selected=self.prep['selected'],pole_sha=self.prep['pole_sha'],chosen_sha=self.prep['chosen_sha'],chosen_ranking=self.prep['chosen_ranking']) if self.prep else None,reason=reason,admitted=admit,effective_pole=result.get('pole_idx') if result else None,effective_status=result.get('trace_status') if result else None,effective_resonance=result.get('resonance') if result else None,trace_len=len(result.get('trace',[])) if result else 0,trace_sha=safe_digest(result.get('trace',[])) if result else None)
   return result
  def mix(q,base,ro,ep,tdr,ca3):
   weights=cue_weights(self.policy,ep,tdr,ca3);r=weighted_mix(q,base,ro,ep,tdr,ca3,weights);pending.update(weights=list(weights),raw_norms=[float(x.norm()) for x in (ep,tdr,ca3)],raw_shas=[sha(x) for x in (ep,tdr,ca3)],effective_norms=[weights[j] if float(v.norm())>0 else 0. for j,v in enumerate((ep,tdr))]+[float(ca3.norm())],mix_sha=sha(r[1]));return r
  src=edit(orig.__func__,[("mesh_base_inputs.extend(vector for vector in\n                       (readout_context, episodic_context, tdr_context)\n                       if float(vector.norm()) > 0.0)\n    mesh_inputs = list(mesh_base_inputs)\n    if float(apical_context.norm()) > 0.0:\n        mesh_inputs.append(apical_context)\n    # Keep the existing equal-strength cue mix for the base context sources,\n    # but preserve CA3's explicit resonance gain. Normalizing apical_context\n    # independently here would turn every nonzero resonance into unit gain.\n    mesh_base_state = torch.stack([\n        F.normalize(vector.to(q_vec), p=2, dim=0) for vector in mesh_base_inputs\n    ], dim=0).sum(dim=0)\n    mesh_state = F.normalize(mesh_base_state + apical_context.to(q_vec), p=2, dim=0)","mesh_base_state, mesh_state, mesh_inputs = experimental_mix(q_vec,mesh_base_inputs,readout_context,episodic_context,tdr_context,apical_context)")],"bounded-reliability-mix",dict(experimental_mix=mix));native=types.MethodType(src,c)
  def wrapped(q,prefix,pos,*args,**kw):
   self.apical=None;pending.clear();r=native(q,prefix,pos,*args,**kw);d,out,_,ids=r;lg=d.get('mesh_decoder',d.get('spiking'));read=clone(loop.decoder_input(loop.last_features));assert sha(read@loop.w_projector)==sha(lg);meta=c._last_mesh_context;obs=dict(pos=int(pos),prefix=list(prefix),out_id=id(out),read_sha=sha(read),input_sha=sha(out.presented_input),logit_sha=sha(lg),tick_ids=[int(f.tick_id) for f in out.zone_event_frames],fresh=bool(loop.last_spike_nonzero),winners=int(loop.last_mesh_winner_count),spikes=int(loop.last_zonal_spike_count),weights=pending['weights'],raw_norms=pending['raw_norms'],raw_shas=pending['raw_shas'],effective_norms=pending['effective_norms'],mix_sha=pending['mix_sha'],apical=self.apical,ca3_trace_status=meta.get('ca3_trace_status'),ca3_swr_status=meta.get('ca3_swr_status'),ca3_cue_available=meta.get('ca3_cue_available'),episode_status=meta.get('episodic_status'),episode_provenance_sha=safe_digest(meta.get('episodic_mesh_provenance')))
   self.latest=obs
   if self.active is not None:self.active.append(obs)
   return r
  c._prepare_language_query=prep;c._language_apical_context=apical;c._language_token_components=wrapped
 def train_event(self,l,co,target,st):
  o=self.latest;assert o is not None and o['out_id']==id(co) and o['pos']==st['pos'] and o['read_sha']==sha(st['current']);
  if st['wave']==self.boundary+1:self.train[(st['i'],st['pos'])]=dict(o,target=int(target))
 def begin(self,wave,i,h,teacher):self.active=[] if wave==self.boundary+1 else None
 def end(self,wave,i,h,teacher,q):
  if self.active is None:return
  self.record('native',i,h,teacher,q,self.active);self.active=None
 def record(self,policy,i,h,teacher,q,obs):
  assert len(obs)==len(q['rows']);out=[]
  for z,r in zip(obs,q['rows']):
   assert (z['pos'],z['prefix'],z['logit_sha'],z['read_sha'],z['input_sha'])==(r['pos'],r['prefix'],r['logit_sha'],r['read_sha'],r['input_sha']);x={k:v for k,v in z.items() if k!='out_id'};x['score']={k:v for k,v in r.items() if k!='read'}
   if teacher:
    tr=self.train[(i,r['pos'])];assert tr['target']==r['target'];x['training_apical']=tr['apical'];x['training_raw_norms']=tr['raw_norms'];x['training_read_sha']=tr['read_sha']
   out.append(x)
  self.trials.append(dict(policy=policy,i=i,history=h,teacher=teacher,decisions=q['decisions'],complete=q['complete'],ticks=q['ticks'],rows=out))
 def final(self,o,c,cases,prompts,wave):
  if wave!=self.boundary+1:return
  assert len(self.trials)==12 and len(self.train)==7;pre=state(c);rr=rng();self.W_sha=pre['W']
  with ExternalEvaluationBackupCache() as cache:
   p=edit(numeric_probe(),[("with c.evaluation_context():","with c.evaluation_context(external_backup_cache=probe_cache):")],"cached-reliability-probe",dict(probe_cache=cache))
   for policy in POLICIES[1:]:
    self.policy=policy
    for i,case in enumerate(cases):
     for h,hist in enumerate(HIST):
      for teacher in (False,True):
       self.active=[];q=frozen(o,c,prompts[i],case['alternative']+[EOS],hist,teacher,p);self.record(policy,i,h,teacher,q,self.active);self.active=None;self.extra+=q['ticks'];assert state(c)==pre and rng()==rr
    print('policy',policy,'free',sum(x['complete'] for x in self.trials if x['policy']==policy and not x['teacher']),'ticks',self.extra,flush=True)
   self.cache=dict(hits=cache.hits,misses=cache.misses,bytes_written=cache.bytes_written)
  self.policy='native';assert state(c)==pre and rng()==rr

def run(a):
 obs=Obs(a.boundary)
 f=edit(historical_run,[("o,c=oldsetup(a,seed);capture.update(initial=state(c),rng=rng(),contract=Contract(c.spiking_language_loop,c));return o,c","o,c=oldsetup(a,seed);obs_install(c);capture.update(initial=state(c),rng=rng(),contract=Contract(c.spiking_language_loop,c));return o,c"),("ctr=capture['contract'];ctr.begin(l,co,int(target),st,cases);r=fn(co,target,*args,**kw)","ctr=capture['contract'];ctr.begin(l,co,int(target),st,cases);obs_train(l,co,target,st);r=fn(co,target,*args,**kw)"),("q=frozen(o,c,prompts[i],cases[i]['alternative']+[EOS],hist,teacher,p);q.update(i=i,history_index=j);qs.append(q)","obs_begin(wave,i,j,teacher);q=frozen(o,c,prompts[i],cases[i]['alternative']+[EOS],hist,teacher,p);obs_end(wave,i,j,teacher,q);q.update(i=i,history_index=j);qs.append(q)"),("print('direction snapshot',a.seed,a.boundary,a.mode,wave,'complete',sum(q['complete'] for q in qs if not q['teacher']),flush=True)","obs_final(o,c,cases,prompts,wave);print('direction snapshot',a.seed,a.boundary,a.mode,wave,'complete',sum(q['complete'] for q in qs if not q['teacher']),flush=True)")],"source-reliability-observer",dict(obs_install=obs.install,obs_train=obs.train_event,obs_begin=obs.begin,obs_end=obs.end,obs_final=obs.final))
 of=edit(online_run,[],"online-source-reliability",dict(historical_run=f));raw=of(a);prior=json.loads((a.online/f'{a.seed}_{a.boundary}_direction.json').read_text());normalized=json.loads(json.dumps(raw,allow_nan=False));assert normalized==prior,'exact prior native online receipt mismatch';assert obs.W_sha==raw['snapshots'][-1]['state']['W'];assert len(obs.trials)==len(POLICIES)*12
 # Exact endpoint score and decision receipts against prior source-only factorial.
 old=json.loads((a.factorial/f'{a.seed}_{a.boundary}.json').read_text());expected={(r['i'],r['history'],r['teacher']):r for r in old['trials'] if r['mask']==3};checks=[]
 for q in obs.trials:
  if q['policy']!='hard0':continue
  z=expected[(q['i'],q['history'],q['teacher'])];qr=json.loads(json.dumps(q,allow_nan=False));match=qr['decisions']==z['decisions'] and qr['complete']==z['complete'] and [r['score'] for r in qr['rows']]==[r['score'] for r in z['rows']];assert match,('hard0 endpoint mismatch after normalization',q['i'],q['history'],q['teacher'],[r['score']['logit_sha'] for r in qr['rows']],[r['score']['logit_sha'] for r in z['rows']]);checks.append([q['i'],q['history'],q['teacher']])
 assert len(checks)==12
 return dict(seed=a.seed,boundary=a.boundary,source=raw['source'],source_digest=raw['source_digest'],exact_prior_receipt=True,prior_sha256=hashlib.sha256((a.online/f'{a.seed}_{a.boundary}_direction.json').read_bytes()).hexdigest(),factorial_reference_sha256=hashlib.sha256((a.factorial/f'{a.seed}_{a.boundary}.json').read_bytes()).hexdigest(),endpoint_checks=checks,native_W_sha=obs.W_sha,policies=list(POLICIES),train_keys=[dict(case=i,pos=p,read_sha=v['read_sha'],target=v['target'],apical=v['apical'],raw_norms=v['raw_norms']) for (i,p),v in sorted(obs.train.items())],trials=obs.trials,native_replay_ticks=raw['physical_ticks'],extra_policy_ticks=obs.extra,physical_ticks=raw['physical_ticks']+obs.extra,SLL=raw['scored'],cache=obs.cache)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--online',type=Path,required=True);p.add_argument('--factorial',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=(302,304),required=True);p.add_argument('--boundary',type=int,choices=(2,8),required=True);a=p.parse_args();a.mode='direction'
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a.assets=a.assets.resolve();a.raw=a.raw.resolve();a.prior=a.prior.resolve();a.online=a.online.resolve();a.factorial=a.factorial.resolve();a.out=a.out.resolve();a.dir=a.raw
 r=run(a);f=a.out/f'{a.seed}_{a.boundary}.json';f.write_text(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.boundary,r['physical_ticks'],r['SLL'],hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
