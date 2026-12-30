#!/usr/bin/env python3
"""R14 source-witnessed transition modes and calibrated uncertainty; detached only."""
import argparse,collections,gzip,itertools,json,math,hashlib
from pathlib import Path
import numpy as np
from temporal_bridge_benchmark import records,event,state,features,observed_transition,obj,render
from source_protocol_common import canonical,sha,require
from transition_bridge import digest
SEEDS=(6599,6673);WORLDS=('context','category','xor','unobserved');MODES=('learned','fixed_context','deranged','flat','dense_shared');EPS=(.001,.01,.05,.1,.25,.5);N=32;D=8;DOSE=.02
FACTOR_NAMES=('context','category','texture','mass','role','context*category','context*texture','context*mass','context*role','category*texture','category*mass','category*role','texture*mass','texture*role','mass*role')

def source_view(raw):
 missing=raw.startswith('Unknown file: ');parse_raw=('Dawn file: '+raw[len('Unknown file: '):])if missing else raw;e=event(parse_raw.encode());z=state(e);c=None if missing else (1 if e['context']=='Dawn'else -1)
 factors=dict(context=c,category=int(z[2]),texture=int(z[4]),mass=int(z[0]),role=int(z[7]))
 for name in FACTOR_NAMES:
  if '*'in name:
   a,b=name.split('*');factors[name]=None if factors[a]is None or factors[b]is None else factors[a]*factors[b]
 x=features(parse_raw.encode());x[8:16]=0 if missing else x[8:16];x[-1]=1. # explicit bias, same32D
 return x,factors

def law(seed,branch,z):
 rng=np.random.default_rng(seed+17093+branch);idx=rng.choice(8,7,replace=False);sgn=rng.choice([-1,1],7);return np.r_[1 if branch==0 else -1,z[idx]*sgn].astype(float)
def state_source(r,y):
 a=event(r['first'].encode());s,t=a['sender'],a['recipient'];s,t=(s,t)if y[0]==1 else(t,s)
 return render(a['context'],'copper'if y[7]==1 else 'bronze',obj(s['name'],s['ref'],y[1],y[3],y[5]),obj(t['name'],t['ref'],y[2],y[4],y[6]),r['template'])
def generate(seed,world):
 rows=[]
 for r in records(seed):
  x,f=source_view(r['first']);z=state(event(r['first'].encode()));branches=(0,1)if world=='unobserved'else (0 if f['context'if world=='context'else'category'if world=='category'else'category*role']==1 else 1,)
  for b in branches:
   y=law(seed,b,z);q=dict(r);q['second']=state_source(r,y);q['raw']=q['first']+'; '+q['second'];q['id']=sha(q['raw'].encode())[:32];q['x']=x.tolist();q['y']=observed_transition(q['first'].encode(),q['second'].encode()).tolist();require(np.array_equal(q['y'],y),'actual next-source relation/facts');rows.append(q)
 require(len({r['id']for r in rows})==len(rows),'distinct source observed transitions');return rows

def branch_from_observation(r):return 0 if observed_transition(r['first'].encode(),r['second'].encode())[0]==1 else 1

class Model:
 def __init__(self,mode,seed,fit):
  self.mode=mode;self.banks=2 if mode in ('learned','fixed_context','deranged')else 1;self.width=5 if self.banks==2 else 10;rng=np.random.default_rng(seed);self.support=np.stack([np.stack([rng.choice(N,self.width,replace=False)for _ in range(D)])for _ in range(self.banks)]);self.v=np.zeros((self.banks,D,self.width));self.corr=np.zeros((self.banks,D,N));self.path=0.;self.writes=0
  if mode=='dense_shared':
   x=np.array([r['x']for r in fit]);y=np.array([r['y']for r in fit]);idx=np.argsort(np.sum(np.abs(y.T@x),axis=0))[-self.width:];self.support[:]=idx
 def matrix(self):
  m=np.zeros((self.banks,D,N));np.put_along_axis(m,self.support,self.v,axis=2);return m
 def hypotheses(self,x):
  # Both banks actually computed (2×8×5=80), not free hidden capacity.
  return np.sum(self.v*x[self.support],axis=2)
 def write(self,x,y,b):
  old=self.matrix();pred=self.hypotheses(x)[b];o=np.outer(y-pred,x);self.corr[b]+=o;delta=np.take_along_axis(o,self.support[b],axis=1);n=np.linalg.norm(delta);require(n>1e-14,'nonzero observed transition gradient');self.v[b]+=DOSE*delta/n;real=float(np.linalg.norm(self.matrix()-old));require(abs(real-DOSE)<2e-10,'actual represented matched write');self.path+=real;self.writes+=1;return real
 def adapt(self):
  old=self.matrix();changes=[]
  if self.mode!='dense_shared':
   for b in range(self.banks):
    for i in range(D):
     k=int(np.argmin(np.abs(self.v[b,i])));prev=int(self.support[b,i,k]);used=set(self.support[b,i]);new=max((j for j in range(N)if j not in used),key=lambda j:abs(self.corr[b,i,j]));v=float(self.v[b,i,k]);
     if abs(v)<=.025 and abs(self.corr[b,i,new])>1.15*abs(self.corr[b,i,prev]):self.support[b,i,k]=new;self.v[b,i,k]=0;changes.append((b,i,prev,new,v))
  self.corr.fill(0);d=float(np.linalg.norm(self.matrix()-old));self.path+=d;return d,changes
 def radial(self,d):
  old=self.matrix();n=float(np.linalg.norm(old))
  if d<=1e-14:return 0.
  require(n>d,'matched structural path infeasible');self.v*=1-d/n;actual=float(np.linalg.norm(self.matrix()-old));require(abs(actual-d)<1e-12,'exact radial matched path');self.path+=actual;return actual

def infer_gate(fit,cal,model):
 reports=[]
 for name in FACTOR_NAMES:
  for polarity in (1,-1):
   stats={};valid=True
   for split,rows in [('fit',fit),('cal',cal)]:
    by=collections.defaultdict(list)
    for r in rows:
     x,f=source_view(r['first']);v=f[name];require(v is not None,'complete observed training factor');b=0 if v*polarity==1 else 1;true=branch_from_observation(r);p=model.hypotheses(x)[b];y=np.array(r['y']);by[r['group']].append((b==true,bool(np.all(p*y>1e-8))))
    z={str(g):dict(n=len(v),branch=sum(x[0]for x in v),joint=sum(x[1]for x in v))for g,v in by.items()};stats[split]=z;valid&=len(z)>=2 and all(v['branch']/v['n']>=.95 for v in z.values())and (split!='cal'or all(v['joint']/v['n']>=.9 for v in z.values()))
   reports.append(dict(factor=name,polarity=polarity,qualified=bool(valid),stats=stats))
 valid=[r for r in reports if r['qualified']];select=min(valid,key=lambda r:(len(r['factor'].split('*')),-sum(x['joint']for x in r['stats']['cal'].values()),r['factor'],r['polarity']))if valid else None
 return select,reports

def from_factor(f,gate):
 if gate is None:return None
 v=f[gate['factor']];return None if v is None else (0 if v*gate['polarity']==1 else 1)
def tuple_index(v):return int(sum((1 if q>0 else 0)<<i for i,q in enumerate(v)))
def hypotheses(model,x,weights):
 h=[tuple_index(q)for q in model.hypotheses(x)];out=collections.Counter();
 for k,w in zip(h,weights):out[k]+=float(w)
 return dict(out)
def dist_for(mode,model,raw,gate,prior,sham_branch=None):
 x,f=source_view(raw);auth=False;branch=None
 if mode=='learned':
  branch=from_factor(f,gate);auth=branch is not None;weights=prior if branch is None else (1.,0.)if branch==0 else(0.,1.)
 elif mode=='wrong_type':
  b=from_factor(f,gate);branch=None if b is None else 1-b;auth=branch is not None;weights=prior if branch is None else (1.,0.)if branch==0 else(0.,1.)
 elif mode=='fixed_context':
  v=f['context'];branch=None if v is None else(0 if v==1 else 1);auth=branch is not None;weights=prior if branch is None else(1.,0.)if branch==0 else(0.,1.)
 elif mode=='deranged':branch=sham_branch;auth=branch is not None;weights=prior if branch is None else(1.,0.)if branch==0 else(0.,1.)
 else:weights=(1.,);auth=True
 return hypotheses(model,x,weights),auth,branch

def proper(h,eps,target):
 p0=eps/256.;ptrue=p0+(1-eps)*h.get(target,0.);s2=256*p0*p0+sum((p0+(1-eps)*v)**2-p0*p0 for v in h.values());top=max(h,key=lambda k:(h[k],-k));conf=p0+(1-eps)*h[top];return -math.log(ptrue),s2-2*ptrue+1,top,conf

def distribution_calibrate(models,cal,gate,prior,sham):
 eps={};qualified={};details={}
 for mode in MODES:
  raw=[]
  for r in cal:
   h,auth,b=dist_for(mode,models[mode],r['first'],gate,prior,sham[r['first']]);target=tuple_index(r['y']);raw.append((r,h,auth,b,target))
  scores=[sum(proper(h,e,t)[0]for _,h,_,_,t in raw)/len(raw)for e in EPS];e=EPS[int(np.argmin(scores))];eps[mode]=e;groups=collections.defaultdict(list)
  for r,h,auth,b,t in raw:
   _,_,top,conf=proper(h,e,t);groups[r['group']].append(top==t and auth)
  g={str(k):sum(v)/len(v)for k,v in groups.items()};qualified[mode]=bool(mode=='learned'and gate is not None or mode!='learned'and min(g.values())>=.9);details[mode]=dict(epsilon=e,cal_nll_grid=scores,cal_group_joint=g,qualified=qualified[mode])
 # Unsafe wrong supplied type uses learned's confidence calibration only; no target calibration for wrong branch.
 eps['wrong_type']=eps['learned'];qualified['wrong_type']=gate is not None;return eps,qualified,details

def sham_map(rows,seed):
 # Source-only deterministic balanced mapping on distinct first bytes per source group,
 # independent of observed y or target. Duplicate first gets one same sham value.
 rng=np.random.default_rng(seed);out={}
 for group in sorted({r['group']for r in rows}):
  keys=sorted({r['first']for r in rows if r['group']==group});z=np.arange(len(keys))%2;rng.shuffle(z);out.update({k:int(b)for k,b in zip(keys,z)})
 return out

def assess(models,rows,gate,prior,eps,qual,sham,missing=False):
 out={}
 for mode in (*MODES,'wrong_type'):
  model=models['learned'if mode=='wrong_type'else mode];q=[]
  for r in rows:
   raw=r['first'];raw='Unknown file: '+raw.split(' file: ',1)[1]if missing else raw;h,auth,b=dist_for(mode,model,raw,gate,prior,sham[r['first']]);target=tuple_index(r['y']);nll,bs,top,conf=proper(h,eps[mode],target);authorized=bool(auth and qual[mode]and conf>=.9)
   q.append(dict(id=r['id'],raw_first=raw,hypotheses={str(k):v for k,v in h.items()},epsilon=eps[mode],top=top,confidence=conf,branch=b,authorized=authorized,correct=top==target,nll=nll,brier=bs,false_confident_incorrect=bool(conf>=.9 and top!=target)))
  out[mode]=q
 return out

def summarize(p):
 return {m:dict(n=len(v),nll=float(np.mean([r['nll']for r in v])),brier=float(np.mean([r['brier']for r in v])),top_correct=sum(r['correct']for r in v),authorized=sum(r['authorized']for r in v),authorized_correct=sum(r['authorized']and r['correct']for r in v),false_confident_incorrect=sum(r['false_confident_incorrect']for r in v))for m,v in p.items()}

def run(seed,world,rows,emit):
 fit=[r for r in rows if r['split']=='fit'];cal=[r for r in rows if r['split']=='cal'];held=[r for r in rows if r['split']=='held'];models={m:Model(m,seed+100,fit)for m in MODES};rng=np.random.default_rng(seed+800);branches=[branch_from_observation(r)for r in fit];perm=np.array(branches);rng.shuffle(perm);deranged={r['id']:int(b)for r,b in zip(fit,perm)};prior=[branches.count(b)/len(branches)for b in (0,1)]
 for epoch in range(8):
  for i in rng.permutation(len(fit)):
   r=fit[i];x=np.array(r['x']);y=np.array(r['y']);_,f=source_view(r['first']);b0=branch_from_observation(r)
   for m,model in models.items():
    b=b0 if m=='learned'else(0 if f['context']==1 else 1)if m=='fixed_context'else deranged[r['id']]if m=='deranged'else 0;d=model.write(x,y,b);emit(dict(kind='write',seed=seed,world=world,epoch=epoch,mode=m,source=r['id'],bank=b,dose=d,matrix_sha=digest(model.matrix())))
  struct={m:b.adapt()for m,b in models.items()};mx=max(d for d,_ in struct.values())
  for m,b in models.items():
   d,changes=struct[m];extra=b.radial(mx-d);emit(dict(kind='structure',seed=seed,world=world,epoch=epoch,mode=m,prune=d,radial=extra,matched_path=mx,changes=changes,matrix_sha=digest(b.matrix())))
 gate,reports=infer_gate(fit,cal,models['learned']);shamcal=sham_map(cal,seed+193);eps,qual,calrep=distribution_calibrate(models,cal,gate,prior,shamcal);emit(dict(kind='frozen_gate',seed=seed,world=world,gate=gate,candidates=reports,prior=prior,calibration=calrep,epsilon=eps,qualified=qual,models={m:dict(matrix=b.matrix().tolist(),support=b.support.tolist(),weights=b.v.tolist(),path=b.path,writes=b.writes)for m,b in models.items()}))
 shamheld=sham_map(held,seed+8193);p=assess(models,held,gate,prior,eps,qual,shamheld);pm=assess(models,held,gate,prior,eps,qual,shamheld,True);emit(dict(kind='held_after_gate',seed=seed,world=world,normal=p,missing_context=pm))
 # Administrative source retraction: withdraw branch0 support; no re-training
 # on any held data and exact untouched branch1 matrix/prediction.
 model=models['learned'];before=model.matrix().copy();removed=[r['id']for r in fit if branch_from_observation(r)==0];kept=[r['id']for r in fit if branch_from_observation(r)==1];model.v[0].fill(0.);after=model.matrix();require(np.array_equal(before[1],after[1])and np.count_nonzero(after[0])==0,'actual branch1 unaffected, revoked branch0 zero');ret=[]
 for r,old in zip(held,p['learned']):
  x,f=source_view(r['first']);b=from_factor(f,gate)
  if b==1 and old['authorized']:
   h=hypotheses(model,x,(0.,1.));nll,bs,top,conf=proper(h,eps['learned'],tuple_index(r['y']));same=h=={int(k):v for k,v in old['hypotheses'].items()}and top==old['top']and conf==old['confidence'];require(same,'exact retained unaffected source hypothesis')
   ret.append(dict(id=r['id'],status='retained_branch1',same=True,correct=old['correct']))
  else:ret.append(dict(id=r['id'],status='withdrawn_or_unresolved_abstain',same=None,correct=None))
 re=dict(removed_fit_sources=removed,kept_fit_sources=kept,unaffected_matrix_before=digest(before[1]),unaffected_matrix_after=digest(after[1]),retained=sum(r['status']=='retained_branch1'for r in ret),withdrawn_or_unresolved=sum(r['status']!='retained_branch1'for r in ret),rows=ret);emit(dict(kind='retraction',seed=seed,world=world,**re));return dict(seed=seed,world=world,gate=gate,calibration=calrep,normal=summarize(p),missing_context=summarize(pm),retraction={k:v for k,v in re.items()if k not in ('rows','removed_fit_sources','kept_fit_sources')})
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False);f=gzip.GzipFile(filename='',mode='wb',fileobj=(out/'receipts.jsonl.gz').open('wb'),mtime=0);results=[]
 def emit(r):f.write((canonical(r)+'\n').encode())
 for seed in SEEDS:
  for world in WORLDS:
   rows=generate(seed,world);(out/f'{seed}_{world}_sources.json').write_text(canonical(rows)+'\n')
   try:results.append(run(seed,world,rows,emit))
   except RuntimeError as err:emit(dict(kind='abstain',seed=seed,world=world,reason=str(err)));results.append(dict(seed=seed,world=world,abstain=str(err)))
 f.close();(out/'summary.json').write_text(canonical(results)+'\n')
if __name__=='__main__':main()
