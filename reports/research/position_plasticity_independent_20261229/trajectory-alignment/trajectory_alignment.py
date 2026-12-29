"""Actual matched train/retrieval component observer, detached physical-code decomposition."""
import argparse,hashlib,itertools,json,math,types
from pathlib import Path
import torch
import torch.nn.functional as F
from probe import clock,sha
from drift_run import state
from direction_credit import run as historical_run
from online_eligibility import run as online_run
from independent_run import edit
from absolute_onset import rng,score,EOS
from ziwago.cognition.language.speech_trace import grounded_zone_trace
BLOCKS=(('afferent',0,64),('history',64,128),('binding',128,384),('population',384,512),('rate',512,516))
FACTORS=('field','population','prior','encoder')
def clone(x):return x.detach().clone()
def norm(x):return float(x.double().norm())
def distance(a,b):
 if a.shape!=b.shape:return dict(shape_a=list(a.shape),shape_b=list(b.shape),same=False,cos=None,l2=None)
 p,q=a.double().reshape(-1),b.double().reshape(-1);den=float(p.norm()*q.norm());return dict(shape_a=list(a.shape),shape_b=list(b.shape),same=sha(a)==sha(b),cos=float(p@q)/den if den>1e-24 else None,l2=float((p-q).norm()),norm_a=float(p.norm()),norm_b=float(q.norm()))
def rebuild(field,pop,prior,E,T,onset,fresh,rate_scale):
 if not fresh:return field.new_zeros(516)
 u=F.normalize(field.sum(dim=(0,1)),dim=0);h=torch.zeros_like(u) if onset or not u.count_nonzero() else prior.to(u)
 history=F.normalize(u+h.roll(1),dim=0);basis=E.reshape(-1,128,256).sum(0);binding=F.normalize((torch.cat((u,h))@basis).square(),dim=0)
 pb=F.adaptive_avg_pool1d(pop.transpose(0,1).unsqueeze(0),4).squeeze(0).transpose(0,1).contiguous();v=torch.stack([r@E for r in pop]);vb=F.adaptive_avg_pool1d(v.transpose(0,1).unsqueeze(0),4).squeeze(0).transpose(0,1).contiguous();p=vb.mean(0)@T;pn=p.norm()
 if bool(pn>1e-6):p=p/pn
 rates=pb.abs().mean(1)*rate_scale;return torch.cat((u,history,binding,p,rates))
def recode(o,enc=None):return rebuild(o['field'],o['pop'],o['prior'],*(enc or (o['E'],o['T'])),o['onset'],o['fresh'],o['rate_scale'])
def components_margin(r,v):return {n:float(r[a:b].double()@v[a:b].double()) for n,a,b in BLOCKS}
def shapley(a,b,v):
 values={}
 for bits in range(16):
  f,p,h,e=[b if bits&(1<<i) else a for i in range(4)];r=rebuild(f['field'],p['pop'],h['prior'],e['E'],e['T'],a['onset'],a['fresh'] and b['fresh'],a['rate_scale']);values[bits]=float(r.double()@v.double())
 sh={}
 for j,k in enumerate(FACTORS):
  s=0.
  for n,m in values.items():
   if n&(1<<j):continue
   k0=n.bit_count();s+=math.factorial(k0)*math.factorial(3-k0)/math.factorial(4)*(values[n|(1<<j)]-m)
  sh[k]=s
 assert abs(sum(sh.values())-(values[15]-values[0]))<1e-8
 return dict(contributions=sh,all_margins=[values[i] for i in range(16)],delta=values[15]-values[0])

class Observer:
 def __init__(self):self.latest=None;self.active=None;self.train={};self.eval={};self.routes=[];self.extra_ticks=0
 def install(self,c):
  l=c.spiking_language_loop;assert l.architecture_id==l.ARCHITECTURE and l.trace_control=='native' and getattr(l,'decoder_axis',None) is None and l.d_features==516
  orig=c._language_token_components;self.c=c;pending={}
  def context(q,syntax,prev,ro,epi,tdr,ca3,mesh,trans):
   pending['sources']={n:clone(x) for n,x in [('query',q),('syntax',syntax),('previous_token',prev),('readout',ro),('episodic',epi),('tdr',tdr),('ca3',ca3),('mesh_mix',mesh),('transmitted',trans)] if x is not None}
  source=edit(orig.__func__,[("token_input = self._transmit_temporal_vector(mesh_state)","token_input = self._transmit_temporal_vector(mesh_state)\n    observe_components(q_vec,syntax_query,previous[-1] if prefix else None,readout_context,episodic_context,tdr_context,apical_context,mesh_state,token_input)")],"physical-alignment-components",{'observe_components':context});native=types.MethodType(source,c)
  def wrapped(q,prefix,pos,*args,**kw):
   pending.clear();prior=clone(l.last_features[64:128]);E=clone(l.mesh_vector_encoder);T=clone(l.temporal_encoder);r=native(q,prefix,pos,*args,**kw);d,out,_,ids=r
   assert sha(E)==sha(l.mesh_vector_encoder) and sha(T)==sha(l.temporal_encoder) and l._active_role_aligned_trace is None
   frames=tuple(out.zone_event_frames);field=grounded_zone_trace(frames,n_zones=l.moe_cortex.n_columns,width=64,bins=l.temporal_bins,expected_population=l.mesh_population_size);read=clone(l.decoder_input(l.last_features));logits=d.get('mesh_decoder',d.get('spiking'));assert sha(read@l.w_projector)==sha(logits);assert sha(out.presented_input)==sha(pending['sources']['transmitted'])
   pop=clone(l.last_mesh_population_ticks);src=torch.cat([f.mesh_final_source.detach().clone() for f in frames]);mass=field.abs().sum((0,2));aux={k:float(c._last_mesh_context.get(k,0) or 0) for k in ('readout_norm','episodic_norm','tdr_norm','ca3_norm','ca3_resonance')}
   o=dict(pos=pos,prefix=list(prefix),out_id=id(out),onset=bool(out.language_onset),fresh=bool(l.last_spike_nonzero),read=read,prior=prior,E=E,T=T,field=clone(field),pop=pop,src=src,rate_scale=l.rate_feature_scale,sources=pending['sources'].copy(),ticks=[int(f.tick_id) for f in frames],mass=mass,winners=int(l.last_mesh_winner_count),spikes=int(l.last_zonal_spike_count),aux=aux,logit_sha=sha(logits),tick=clock(c),role_mode=bool(kw.get('include_auxiliary_heads',True)))
   recovered=recode(o);o['recode_error']=float((recovered-read).abs().max());o['recode_exact']=sha(recovered)==sha(read);assert o['recode_error']<2e-6,(o['recode_error'],pos,o['fresh'])
   self.latest=o
   if self.active is not None:self.active.append(o)
   return r
  c._language_token_components=wrapped;self.orig=orig
 def train_event(self,l,co,target,st):
  o=self.latest;assert o is not None and o['out_id']==id(co) and o['pos']==st['pos'] and sha(o['read'])==sha(st['current']);key=(st['wave'],st['i'],st['pos']);assert key not in self.train;self.train[key]=dict(o,target=int(target)) if st['wave']>=self.boundary else None
  if self.train[key] is None:del self.train[key]
 def begin(self,wave,i,h,teacher):
  self.active=[] if wave==self.boundary+1 and teacher else None
 def end(self,wave,i,h,teacher,q):
  if self.active is None:return
  assert len(self.active)==len(q['rows']);
  for o,r in zip(self.active,q['rows']):
   assert (o['pos'],o['prefix'],o['logit_sha'],sha(o['read']))==(r['pos'],r['prefix'],r['logit_sha'],r['read_sha'])
   self.eval[(i,h,r['pos'])]=dict(o,target=r['target'])
  self.active=None
 def route(self,c,prompt,targets,case,mode):
  before=state(c);rr=rng();b=clock(c);self.active=[];rows=[];l=c.spiking_language_loop
  with c.evaluation_context():
   if mode!='no_release':c.moe_cortex.release_fast_spike_adaptation()
   q,poles,_=c._prepare_language_query(prompt,c.compute_stimulus_vec64(c.encode_text(prompt)),fast=True,query_preparation_mode='consistent');q=c._decoder_query(q,poles)
   if mode!='no_son':c.son_column.reset_for_new_stimulus(q,initial_epistemic_drive=1.)
   for pos,t in enumerate(targets):
    prefix=targets[:pos]
    if mode=='training_readonly':
     memory=c._episodic_language_votes(q,prefix)[0];d,out,_,ids=c._language_token_components(q,prefix,pos,cortical_learning=False,episodic_votes=memory);lg=d['spiking']
    else:ids,lg,out,_=c._language_token_distribution(q,prefix,pos)
    rows.append(score(list(ids),lg,t))
   ticks=clock(c)-b
  assert state(c)==before and rng()==rr
  obs=self.active;self.active=None;assert len(obs)==len(targets);self.extra_ticks+=ticks;result=[]
  for i,(o,r) in enumerate(zip(obs,rows)):
   ref=self.eval[(case,0,i)];assert r['logit_sha']==o['logit_sha'];result.append(dict(pos=i,target=targets[i],margin=r['margin'],argmax=r['argmax'],logit_sha=r['logit_sha'],reference_logit_sha=ref['logit_sha'],same_read=sha(o['read'])==sha(ref['read']),fresh=o['fresh'],context=distance(o['sources']['transmitted'],ref['sources']['transmitted']),query=distance(o['sources']['query'],ref['sources']['query']),read=distance(o['read'],ref['read']),physical_ticks=len(o['ticks']),reference_ticks=len(ref['ticks'])))
  if mode=='native_reset':assert all(r['logit_sha']==r['reference_logit_sha'] for r in result),'native repeat mismatch'
  self.routes.append(dict(case=case,mode=mode,ticks=ticks,rows=result,rollback=True))
 def final(self,c,cases,prompts,wave):
  if wave!=self.boundary+1:return
  self.W=clone(c.spiking_language_loop.w_projector);self.ids=list(c.spiking_language_loop.token_ids);self.W_sha=sha(self.W)
  for i,case in enumerate(cases):
   for mode in ('native_reset','no_release','no_son','training_readonly'):self.route(c,prompts[i],case['alternative']+[EOS],i,mode)

def run(a):
 obs=Observer();obs.boundary=a.boundary
 f=edit(historical_run,[("o,c=oldsetup(a,seed);capture.update(initial=state(c),rng=rng(),contract=Contract(c.spiking_language_loop,c));return o,c","o,c=oldsetup(a,seed);obs_install(c);capture.update(initial=state(c),rng=rng(),contract=Contract(c.spiking_language_loop,c));return o,c"),("ctr=capture['contract'];ctr.begin(l,co,int(target),st,cases);r=fn(co,target,*args,**kw)","ctr=capture['contract'];ctr.begin(l,co,int(target),st,cases);obs_train(l,co,target,st);r=fn(co,target,*args,**kw)"),("q=frozen(o,c,prompts[i],cases[i]['alternative']+[EOS],hist,teacher,p);q.update(i=i,history_index=j);qs.append(q)","obs_begin(wave,i,j,teacher);q=frozen(o,c,prompts[i],cases[i]['alternative']+[EOS],hist,teacher,p);obs_end(wave,i,j,teacher,q);q.update(i=i,history_index=j);qs.append(q)"),("print('direction snapshot',a.seed,a.boundary,a.mode,wave,'complete',sum(q['complete'] for q in qs if not q['teacher']),flush=True)","obs_final(c,cases,prompts,wave);print('direction snapshot',a.seed,a.boundary,a.mode,wave,'complete',sum(q['complete'] for q in qs if not q['teacher']),flush=True)")],"physical-trajectory-observer",dict(obs_install=obs.install,obs_train=obs.train_event,obs_begin=obs.begin,obs_end=obs.end,obs_final=obs.final))
 of=edit(online_run,[],"online-physical-observer",dict(historical_run=f));raw=of(a);prior=json.loads((a.online/f'{a.seed}_{a.boundary}_direction.json').read_text());normalized=json.loads(json.dumps(raw,allow_nan=False));assert normalized==prior,'prior entire online scalar receipt mismatch';assert obs.W_sha==raw['snapshots'][-1]['state']['W'];ids=obs.ids;W=obs.W;rows=[]
 for (i,h,p),b in sorted(obs.eval.items()):
  a0=obs.train[(a.boundary+1,i,p)];assert a0['target']==b['target'] and a0['prefix']==b['prefix'] and a0['onset']==b['onset'];t=b['target'];ev=score(ids,b['read']@W,t);assert ev['logit_sha']==b['logit_sha'];tr=score(ids,a0['read']@W,t);v=W[:,ids.index(t)]-W[:,ids.index(ev['rival'])]
  vals=dict(i=i,history=h,pos=p,target=t,train_fresh=a0['fresh'],eval_fresh=b['fresh'],train_read_sha=sha(a0['read']),eval_read_sha=sha(b['read']),train_logit_at_final_W=tr['logit_sha'],eval_logit_sha=ev['logit_sha'],train_margin=tr['margin'],eval_margin=ev['margin'],eval_rival=ev['rival'],train_rival=tr['rival'],train_ticks=len(a0['ticks']),eval_ticks=len(b['ticks']),train_winners=a0['winners'],eval_winners=b['winners'],train_spikes=a0['spikes'],eval_spikes=b['spikes'],train_recode_error=a0['recode_error'],eval_recode_error=b['recode_error'],train_recode_exact=a0['recode_exact'],eval_recode_exact=b['recode_exact'],source_distances={k:distance(a0['sources'][k],b['sources'][k]) for k in a0['sources'] if k in b['sources']},train_aux=a0['aux'],eval_aux=b['aux'],raw_distances={k:distance(a0[k],b[k]) for k in ('field','pop','prior','E','T','read','mass')},source_assignments=distance(a0['src'],b['src']),block_distances={k:distance(a0['read'][lo:hi],b['read'][lo:hi]) for k,lo,hi in BLOCKS})
  if a0['fresh'] and b['fresh']:
   d=components_margin(b['read']-a0['read'],v);m0=float(a0['read'].double()@v.double());m1=float(b['read'].double()@v.double());assert abs(sum(d.values())-(m1-m0))<1e-5
   cross=[]
   for ri,u in enumerate((a0,b)):
    for ei,e in enumerate((a0,b)):
     x=recode(u,(e['E'],e['T']));sc=score(ids,x@W,t);cross.append(dict(packet=ri,encoder=ei,margin=sc['margin'],fixed_rival_margin=float(x.double()@v.double()),argmax=sc['argmax']))
   vals.update(fixed_rival_train=m0,fixed_rival_eval=m1,block_delta=d,encoder_cross=cross)
   if (ev['margin']<0) or (i==0 and p==0 and h==0):vals['offline_shapley']=shapley(a0,b,v)
  rows.append(vals)
 return dict(seed=a.seed,boundary=a.boundary,source=raw['source'],source_digest=raw['source_digest'],exact_prior_receipt=True,prior_sha256=hashlib.sha256((a.online/f'{a.seed}_{a.boundary}_direction.json').read_bytes()).hexdigest(),native_W_sha=obs.W_sha,rows=rows,routes=obs.routes,native_replay_ticks=raw['physical_ticks'],extra_route_ticks=obs.extra_ticks,physical_ticks=raw['physical_ticks']+obs.extra_ticks,SLL=raw['scored'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--online',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=(302,304),required=True);p.add_argument('--boundary',type=int,choices=(2,8),required=True);a=p.parse_args();a.mode='direction'
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a.assets=a.assets.resolve();a.raw=a.raw.resolve();a.prior=a.prior.resolve();a.online=a.online.resolve();a.out=a.out.resolve();a.dir=a.raw
 r=run(a);f=a.out/f'{a.seed}_{a.boundary}.json';f.write_text(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.boundary,r['physical_ticks'],r['SLL'],hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
