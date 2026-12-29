"""Experimental physically scoped local rank-one feature projection, full-vocabulary anchor bounds."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,LinearConstraint
import torch
from probe import clock,sha,PIN
from drift_run import state
from independent_run import fresh_base,edit,fc
from adaptive_credit import Contract,factor
from absolute_onset import numeric_probe,frozen,rng,score,HIST,G,EOS
from ziwago.organism.trainer_handoff import runtime_source_sha256
TOL=2e-6

def intervals(logits,targets,error,gain):
    z=np.asarray(logits,dtype=np.float64); e=np.asarray(error,dtype=np.float64); lo=[];hi=[];floors=[]
    for row,t in zip(z,targets):
        d=row[t]-row; d[t]=np.inf; floor=min(.1,float(d.min())); b=floor-TOL-d; a=gain*(e[t]-e)
        lows=b[a>1e-14]/a[a>1e-14]; highs=b[a< -1e-14]/a[a< -1e-14]
        l=float(max(lows,default=-np.inf)); h=float(min(highs,default=np.inf)); assert l<=0<=h
        lo.append(l);hi.append(h);floors.append(floor)
    return np.array(lo),np.array(hi),np.array(floors)

def project(stock,A,lo,hi):
    stock=np.asarray(stock,dtype=np.float64);A=np.asarray(A,dtype=np.float64);norm=np.linalg.norm(stock)
    _,s,V=np.linalg.svd(np.vstack([stock,A]),full_matrices=False); B=V[s>max(1e-12,s[0]*1e-10)]
    C=A@B.T;v0=B@stock;dots=A@stock
    if np.all(dots>=lo-1e-10) and np.all(dots<=hi+1e-10):return stock.copy(),dict(status='stock_feasible',rank=len(B),iterations=0)
    scale=max(norm,1e-12); finite=np.isfinite(lo)|np.isfinite(hi); D=C[finite]*scale;low=lo[finite];high=hi[finite]; q=v0/scale
    res=minimize(lambda v:.5*np.sum((v-q)**2),np.zeros_like(q),jac=lambda v:v-q,method='SLSQP',constraints=[LinearConstraint(D,low,high)],options={'ftol':1e-12,'maxiter':250})
    x=B.T@res.x*scale; dots=A@x
    ok=res.success and np.all(dots>=lo-2e-7) and np.all(dots<=hi+2e-7) and np.linalg.norm(x)<=norm+1e-7
    if not ok:return np.zeros_like(stock),dict(status='solver_refused_zero',rank=len(B),iterations=int(res.nit),message=str(res.message))
    return x,dict(status='projected',rank=len(B),iterations=int(res.nit))

def margins(logits,ts):
    q=logits.clone(); idx=torch.arange(len(ts)); target=q[idx,ts].clone();q[idx,ts]=-torch.inf;return target-q.max(dim=1).values

def run(a):
 old=fc.run;oldsetup=fc.setup;capture={};trace=[];events=[];snaps=[];interventions=[];p=numeric_probe()
 prior=json.loads((a.prior/f'{a.seed}_fast.json').read_text());assert prior['mode']=='fast'
 stop=a.boundary+1; sham=None
 if a.mode=='sham':
  sham=json.loads((a.out/f'{a.seed}_{a.boundary}_direction.json').read_text());assert sham['mode']=='direction'
  dose_map={tuple(r['key']):r['actual_norm'] for r in sham['interventions']}
 def setup_hook(a,seed):
  o,c=oldsetup(a,seed);capture.update(initial=state(c),rng=rng(),contract=Contract(c.spiking_language_loop,c));return o,c
 def credit_factor(cases,y,pos,wave):return factor(cases,y,pos,prior['schedule'][wave-1]['shares'] if wave<=a.boundary else {str(G):.7})
 def learn_wrap(l,co,target,fn,args,kw,st,cases):
  ctr=capture['contract'];ctr.begin(l,co,int(target),st,cases);r=fn(co,target,*args,**kw);z=ctr.end(r);z.update(status=r.get('loss_status'),actual_w_norm=r.get('readout_applied_delta_norm',0));events.append(z);return r
 def before_write(w,features,error,st):capture['contract'].write(w,features,error,st)
 def local_update(orig,w,x,error,g,kw,st,features):
  if st['wave']<=a.boundary:return orig(w,x,error,g,**kw)
  assert kw['optimizer']=='sgd' and kw['weight_decay']==0.0 and float(g)>0
  key=(st['wave'],st['i'],st['pos']);ids=capture['ids']; X=torch.stack(capture['anchor_x']+[features]);ts=torch.tensor(capture['anchor_t']+[ids.index(st['target'])]);
  before=X@w; before_m=margins(before,ts);lo,hi,floors=intervals(before.double().numpy(),ts.tolist(),error.double().numpy(),float(g));stock_norm=float(g)*float(x.double().norm())*float(error.double().norm());
  stockdots=X.double().numpy()@x.double().numpy()
  if a.mode=='direction':
   xp,meta=project(x.double().numpy(),X.double().numpy(),lo,hi);new=torch.tensor(xp,dtype=x.dtype)
  else:
   desired=dose_map.get(key);scale=1. if desired is None else desired/max(stock_norm,1e-30);new=x*scale;meta=dict(status='matched_sham' if desired is not None else 'unmatched_stock',desired=desired,scale=scale)
  actual=orig(w,new,error,g,**kw); after=X@w;after_m=margins(after,ts); predicted=(X@new).unsqueeze(1)*(error*float(g)).unsqueeze(0)
  # Full-vocab exact post-update all-anchor residual, with FP32 rounding independently checked.
  err=float((after-before-predicted).abs().max()); slack=after_m.double().numpy()-floors
  rec=dict(key=list(key),target=st['target'],original_x_sha=sha(x),applied_x_sha=sha(new),error_sha=sha(error),stock_norm=stock_norm,actual_norm=float(actual[1]),feature_norm_ratio=float(new.double().norm()/max(1e-30,float(x.double().norm()))),before_margin=before_m.tolist(),after_margin=after_m.tolist(),floors=floors.tolist(),min_slack=float(slack.min()),violations=int((slack < -2e-5).sum()),stock_violation_count=int(((stockdots<lo-2e-7)|(stockdots>hi+2e-7)).sum()),prediction_max_error=err,**meta)
  if a.mode=='direction':assert rec['violations']==0 and rec['actual_norm']<=stock_norm+2e-5,rec
  interventions.append(rec);return actual
 def dose(st,r,g,f,features,x):trace.append(dict(wave=st['wave'],i=st['i'],pos=st['pos'],target=st['target'],factor=f,gain=g,actual_update_norm=float(r[1]),read_sha=sha(features),direction_sha=sha(x)))
 def measure(o,c,cases,prompts,wave):
  if wave not in (a.boundary,stop):return
  qs=[]
  for i,q in enumerate(cases):
   for j,hist in enumerate(HIST):
    for teacher in (False,True):
     q=frozen(o,c,prompts[i],cases[i]['alternative']+[EOS],hist,teacher,p);q.update(i=i,history_index=j);qs.append(q)
  st=state(c);ss=dict(wave=wave,state=st,rng=rng(),queries=qs);snaps.append(ss)
  if wave==a.boundary:
   old_s=next(z for z in prior['snapshots'] if z['wave']==wave);assert st['W']==old_s['W_sha'] and st['owners_sha']==old_s['owner_state']
   assert trace==[r for r in prior['trace'] if r['wave']<=wave]
   for q,z in zip(qs,old_s['queries']):assert (q['i'],q['history_index'],q['teacher'],q['decisions'],q['complete'])==(z['i'],z['history_index'],z['teacher'],z['decisions'],z['complete']) and [r['logit_sha'] for r in q['rows']]==[r['logit_sha'] for r in z['rows']]
   l=c.spiking_language_loop;ids=list(l.token_ids);ax=[];at=[];ak=[]
   for q in qs:
    if q['teacher'] and q['history_index']==0:
     for r in q['rows']:
      assert r['correct_prefix']
      if r['fresh']:
       u=torch.tensor(r['read'],dtype=l.w_projector.dtype);assert sha(u@l.w_projector)==r['logit_sha'];ax.append(u);at.append(ids.index(r['target']));ak.append([q['i'],r['pos'],r['target'],r['read_sha']])
   capture.update(anchor_x=ax,anchor_t=at,anchor_keys=ak,ids=ids)
  print('direction snapshot',a.seed,a.boundary,a.mode,wave,'complete',sum(q['complete'] for q in qs if not q['teacher']),flush=True)
 fc.setup=setup_hook
 fc.run=edit(old,[("n=len(updates);r=orig_learn(co,target_token,*args,**kw)","n=len(updates);r=local_learn(l,co,target_token,orig_learn,args,kw,state,cases)"),("factor=1./freq[y] if scaled and y!=es else 1.;g=float(gain)*factor","local_before_write(weights,features,error,state);factor=local_factor(cases,y,state['pos'],state['wave']);g=float(gain)*factor"),("r=orig_update(weights,x,error,g if factor!=1. else gain,**kw)","r=direction_update(orig_update,weights,x,error,g if factor!=1. else gain,kw,state,features);local_dose(state,r,g,factor,features,x)"),("for wave in range(1,13):","for wave in range(1,local_stop+1):"),("if wave in (1,4,8,12):print('frequency',seed,scaled,wave,clock(c),flush=True)","local_measure(o,c,cases,prompts,wave)\n        if wave in (1,4,8,12):print('frequency',seed,scaled,wave,clock(c),flush=True)")],"rank-one-local-direction",dict(local_learn=learn_wrap,local_before_write=before_write,local_factor=credit_factor,local_dose=dose,local_measure=measure,local_stop=stop,direction_update=local_update))
 try:o,c,base=fresh_base(a,a.seed,True,True)
 finally:fc.run=old;fc.setup=oldsetup
 assert capture['initial']==prior['initial'] and list(capture['rng'])==prior['rng']
 ref=json.loads((a.raw/f'fresh_{a.seed}_stock.json').read_text())['result']['base'];assert base['cases']==ref['cases'] and base['owners']==ref['owners'] and len(base['training'])==2*stop
 assert len(trace)==base['sll']==len(base['updates'])==sum(z['used'] for z in events) and len(events)==7*stop and capture['contract'].event is None
 assert len(interventions)==sum(z['used'] and z['key'][0]==stop for z in events)
 for r,z in zip(trace,base['updates']):assert (r['wave'],r['i'],r['pos'],r['target'],r['factor'],r['gain'])==(z['wave'],z['i'],z['position'],z['target'],z['factor'],z['gain'])
 assert len(snaps)==2 and snaps[-1]['state']['W']==base['projector']
 for q in snaps[-1]['queries']:
  old=(base['teacher'] if q['teacher'] else base['free'])[q['i']*3+q['history_index']];assert q['decisions']==old['decisions'] and q['complete']==old['complete'] and [r['logit_sha'] for r in q['rows']]==[r['logit_sha'] for r in old['rows']]
 for ss in snaps:
  for q in ss['queries']:
   for r in q['rows']:r.pop('read')
 return dict(seed=a.seed,boundary=a.boundary,mode=a.mode,source=PIN,source_digest=runtime_source_sha256(),initial=capture['initial'],rng=capture['rng'],anchor_keys=capture['anchor_keys'],trace=trace,events=events,interventions=interventions,snapshots=snaps,scored=base['sll'],base_physical_ticks=base['physical_ticks'],extra_probe_ticks=sum(q['ticks'] for ss in snaps for q in ss['queries']),physical_ticks=base['physical_ticks']+sum(q['ticks'] for ss in snaps for q in ss['queries']),rollback_verified=True,prefix_exact=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=(302,304),required=True);p.add_argument('--boundary',type=int,choices=(2,8),required=True);p.add_argument('--mode',choices=('direction','sham'),required=True);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a.assets=a.assets.resolve();a.raw=a.raw.resolve();a.prior=a.prior.resolve();a.out=a.out.resolve();a.dir=a.raw
 r=run(a);f=a.out/f'{a.seed}_{a.boundary}_{a.mode}.json';f.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.boundary,a.mode,r['physical_ticks'],r['scored'],hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
