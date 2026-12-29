"""Public native exact-prefix replay; offline actual full-vocab multiclass feasibility."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog,minimize,LinearConstraint,nnls
import torch
from probe import clock,sha,PIN
from drift_run import state
from independent_run import fresh_base,edit,fc
from adaptive_credit import Contract,factor
from absolute_onset import numeric_probe,frozen,rng,score,HIST,G,Q,P,EOS
from ziwago.organism.trainer_handoff import runtime_source_sha256
TRACK=(G,Q,P,EOS)
def solve_geometry(X,ys,logits,outsider,selected,margin=.1):
 # X actual float64 reads, logits selected columns, outsider exact full vocabulary maximum.
 X=np.asarray(X,dtype=np.float64);logits=np.asarray(logits,dtype=np.float64);outsider=np.asarray(outsider,dtype=np.float64)
 sel=list(selected);assert sel and len(ys)==len(X)==len(logits)==len(outsider) and logits.shape[1]==4
 _,sv,vt=np.linalg.svd(X[sel],full_matrices=False);B=vt[sv>max(1e-12,sv[0]*1e-10)];r=len(B)
 if r==0:return dict(status='zero_rank'),None
 A=[];b=[];who=[]
 for i in sel:
  t=ys[i];f=X[i]@B.T
  for j in range(5):
   if j==t:continue
   v=np.zeros((r,4));v[:,t]=f
   if j<4:v[:,j]=-f
   rival=logits[i,j] if j<4 else outsider[i]
   A.append(v.ravel());b.append(margin-(logits[i,t]-rival));who.append([i,j])
 A=np.stack(A);b=np.array(b)
 lp=linprog(np.zeros(r*4),A_ub=-A,b_ub=-b,bounds=[(None,None)]*(r*4),method='highs')
 common=dict(rank=r,constraints=len(b),linear_status=int(lp.status),constraint_ids=who)
 if not lp.success:return dict(status='linear_infeasible' if lp.status==2 else 'linear_solver_failure',**common),None
 res=minimize(lambda z:.5*float(z@z),lp.x,jac=lambda z:z,method='SLSQP',constraints=[LinearConstraint(A,b,np.inf)],options=dict(ftol=1e-12,maxiter=1000))
 z=res.x;slack=A@z-b;active=slack<=1e-6
 lam=np.zeros(len(b))
 if active.any():lam[active],_=nnls(A[active].T,z,maxiter=10000)
 kkt=float(np.linalg.norm(z-A.T@lam));comp=float(np.max(np.abs(slack*lam)))
 result=dict(status='solved' if res.success and min(slack)>=-1e-7 and kkt<1e-5 and comp<1e-5 else 'minimum_norm_solver_unverified',**common,minimum_slack=float(min(slack)),KKT_stationarity=kkt,KKT_complementarity=comp,delta_norm=float(np.linalg.norm(z)),active=int(active.sum()),iterations=int(res.nit))
 if result['status']!='solved':return result,None
 delta=B.T@z.reshape(r,4);assert abs(float(np.linalg.norm(delta))-result['delta_norm'])<1e-8
 return result,delta
def run(a):
 old=fc.run;oldsetup=fc.setup;capture={};trace=[];events=[];p=numeric_probe()
 prior=json.loads((a.prior/f'{a.seed}_fast.json').read_text());assert prior['mode']=='fast'
 def setup_hook(a,seed):
  o,c=oldsetup(a,seed);capture.update(initial=state(c),rng=rng(),contract=Contract(c.spiking_language_loop,c));return o,c
 def learn_wrap(l,co,target,fn,args,kw,st,cases):
  ctr=capture['contract'];ctr.begin(l,co,int(target),st,cases);r=fn(co,target,*args,**kw);z=ctr.end(r);events.append(z);return r
 def before_write(w,features,error,st):capture['contract'].write(w,features,error,st)
 def credit_factor(cases,y,pos,wave):return factor(cases,y,pos,prior['schedule'][wave-1]['shares'])
 def dose(st,r,g,f,features,x):trace.append(dict(wave=st['wave'],i=st['i'],pos=st['pos'],target=st['target'],factor=f,gain=g,actual_update_norm=float(r[1]),read_sha=sha(features),direction_sha=sha(x)))
 def measure(o,c,cases,prompts,wave):
  if wave!=a.boundary:return
  ss=next(z for z in prior['snapshots'] if z['wave']==wave);st=state(c);assert st['W']==ss['W_sha'] and st['owners_sha']==ss['owner_state']
  assert trace==[r for r in prior['trace'] if r['wave']<=wave]
  l=c.spiking_language_loop;W=l.w_projector.detach().clone();ids=list(l.token_ids);rows=[];log=[]
  for i,q in enumerate(cases):
   for j,hist in enumerate(HIST):
    z=frozen(o,c,prompts[i],q['alternative']+[EOS],hist,True,p)
    old=next(x for x in ss['queries'] if x['teacher'] and x['i']==i and x['history_index']==j)
    assert [r['logit_sha'] for r in z['rows']]==[r['logit_sha'] for r in old['rows']]
    for r in z['rows']:
     assert r['correct_prefix'] and r['target'] in TRACK
     x=torch.tensor(r.pop('read'),dtype=W.dtype);lg=x@W;assert sha(lg)==r['logit_sha'];cols=[ids.index(t) for t in TRACK]
     other=lg.clone();other[cols]=-torch.inf;ix=int(other.argmax());r.update(i=i,history=j,outside_max=float(other[ix]),outside_id=ids[ix]);rows.append(r);log.append((x,lg))
    capture['probe_ticks']=capture.get('probe_ticks',0)+z['ticks']
  assert state(c)==st
  capture.update(boundary=st,rows=rows,log=log,W=W,ids=ids)
 fc.setup=setup_hook
 fc.run=edit(old,[("n=len(updates);r=orig_learn(co,target_token,*args,**kw)","n=len(updates);r=local_learn(l,co,target_token,orig_learn,args,kw,state,cases)"),("factor=1./freq[y] if scaled and y!=es else 1.;g=float(gain)*factor","local_before_write(weights,features,error,state);factor=local_factor(cases,y,state['pos'],state['wave']);g=float(gain)*factor"),("r=orig_update(weights,x,error,g if factor!=1. else gain,**kw)","r=orig_update(weights,x,error,g if factor!=1. else gain,**kw);local_dose(state,r,g,factor,features,x)"),("for wave in range(1,13):","for wave in range(1,local_stop+1):"),("if wave in (1,4,8,12):print('frequency',seed,scaled,wave,clock(c),flush=True)","local_measure(o,c,cases,prompts,wave)\n        if wave in (1,4,8,12):print('frequency',seed,scaled,wave,clock(c),flush=True)")],"public-native-multiclass-feasibility",dict(local_learn=learn_wrap,local_before_write=before_write,local_factor=credit_factor,local_dose=dose,local_measure=measure,local_stop=a.boundary))
 try:o,c,base=fresh_base(a,a.seed,True,True)
 finally:fc.run=old;fc.setup=oldsetup
 assert capture['initial']==prior['initial'] and list(capture['rng'])==prior['rng'] and capture['boundary']['W']==base['projector']
 assert len(trace)==base['sll']==sum(z['used'] for z in events)
 rows,log,W,ids=[capture[k] for k in ('rows','log','W','ids')];cols=[ids.index(t) for t in TRACK]
 X=np.stack([x.double().numpy() for x,lg in log]);ys=[TRACK.index(r['target']) for r in rows];logits=np.array([r['scores'] for r in rows]);outsider=np.array([r['outside_max'] for r in rows])
 fits={}
 for mode in ('mixed','all'):
  candidate=[i for i,r in enumerate(rows) if r['history']==0 and (mode=='all' or r['target']==G)]
  sel=[i for i in candidate if rows[i]['fresh']]
  meta,delta=solve_geometry(X,ys,logits,outsider,sel) if sel else (dict(status='eventless'),None)
  meta.update(training_rows=len(candidate),physical_training_rows=len(sel),missing=len(candidate)-len(sel))
  if delta is not None:
   wd=W[:,cols].clone();new=wd+torch.tensor(delta,dtype=W.dtype)
   evals=[]
   for i,(r,(x,lg)) in enumerate(zip(rows,log)):
    # exact frozen-read full scores with only detached selected columns replaced, not native W.
    y=lg.clone();y[cols]=x@new;sc=score(ids,y,r['target'])
    evals.append(dict(i=r['i'],history=r['history'],pos=r['pos'],target=r['target'],fresh=r['fresh'],old_margin=r['margin'],new_margin=sc['margin'],old_rank=r['rank'],new_rank=sc['rank'],old_rival=r['rival'],new_rival=sc['rival'],new_argmax=sc['argmax'],offline_score_sha=sc['logit_sha']))
   meta['evaluation']=evals;meta['min_fitted_float32_margin']=min(evals[i]['new_margin'] for i in sel);assert meta['min_fitted_float32_margin']>=.1-1e-5
  fits[mode]=meta
 assert sha(c.spiking_language_loop.w_projector)==capture['boundary']['W'] and state(c)==capture['boundary']
 return dict(seed=a.seed,boundary=a.boundary,source=PIN,source_digest=runtime_source_sha256(),checkpoint=capture['boundary'],exact_prefix=True,rows=rows,fits=fits,physical_ticks=base['physical_ticks']+capture['probe_ticks'],extra_probe_ticks=capture['probe_ticks'],SLL=base['sll'],trace_count=len(trace),native_write_after_checkpoint=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=(302,304),required=True);p.add_argument('--boundary',type=int,choices=(2,8),required=True);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a.assets=a.assets.resolve();a.raw=a.raw.resolve();a.prior=a.prior.resolve();a.out=a.out.resolve();a.dir=a.raw
 r=run(a);f=a.out/f'{a.seed}_{a.boundary}.json';f.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.boundary,r['physical_ticks'],r['SLL'],hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
