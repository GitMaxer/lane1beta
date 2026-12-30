#!/usr/bin/env python3
"""R15 adaptive family/geometry selection, source-only FIT/CAL, equal deployed budget."""
import argparse,collections,gzip,itertools,json,math
from pathlib import Path
import numpy as np
from adverse_transition_stress import world_records,render_second
from temporal_bridge_benchmark import records,event,state,observed_transition
from source_protocol_common import canonical,sha,require
from transition_bridge import digest,step_scale
SEEDS=(6791,6823);WORLDS=('sparse','dense_shared','dense_context','parity3','mixed_nonlinear','conflict')
FAMILIES=('fixed_raw','adaptive_raw','shared_dense_raw','rank2_raw','fixed_poly','adaptive_poly','shared_dense_poly','typed_local_poly','frozen_poly','deranged_poly')
DEPLOY=tuple(m for m in FAMILIES if m!='deranged_poly');PAIRS=tuple(itertools.combinations(range(8),2));TRIPLES=tuple(itertools.combinations(range(8),3));P=193;D=8;DOSE=.02;EPOCHS=8
RAW=tuple(range(8))+tuple(range(92,100))+tuple(8+PAIRS.index(tuple(sorted((i,(i-1)%8))))for i in range(8))+tuple(range(184,191))+(192,);require(len(set(RAW))==32,'raw32 distinct')
POLY=tuple(range(P));QS=(0,.1,.2,.3,.4)
def lib(raw):
 missing=raw.startswith('Unknown file: ');text='Dawn file: '+raw[len('Unknown file: '):]if missing else raw;e=event(text.encode());z=state(e);c=0. if missing else(1. if e['context']=='Dawn'else-1.);p=np.array([z[i]*z[j]for i,j in PAIRS]);t=np.array([z[i]*z[j]*z[k]for i,j,k in TRIPLES]);base=np.r_[z,p,t];h=__import__('hashlib').sha256((e['sender']['ref']+'|'+e['recipient']['ref']).encode()).digest();nu=np.array([1. if b&1 else -1. for b in h[:8]]);return np.r_[base,c*base,nu,1.],None if missing else (0 if c==1 else 1)
def mixed(seed):
 rng=np.random.default_rng(seed+10771);inds=[rng.choice(92,(8,3),replace=True)for _ in range(2)];sign=[rng.choice([-1,1],(8,3))for _ in range(2)];out=[]
 for r in records(seed):
  x,_=lib(r['first']);d=r['domain'];v=np.sum(x[inds[d]]*sign[d]*np.array([1.,.8,.35]),axis=1);y=np.where(v>=0,1,-1);q=dict(r);q['second']=render_second(r,y);q['raw']=q['first']+'; '+q['second'];q['id']=sha(q['raw'].encode())[:32];q['y']=observed_transition(q['first'].encode(),q['second'].encode()).tolist();require(np.array_equal(q['y'],y),'actual source observation mixed law');out.append(q)
 return out

def data(seed,world):
 rows=mixed(seed)if world=='mixed_nonlinear'else world_records(seed,world)
 for r in rows:r['library']=lib(r['first'])[0].tolist()
 return rows

def logistic(y,p):
 return y/(1.+np.exp(np.clip(y*p,-50,50)))

class Family:
 def __init__(self,name,seed,init):
  self.name=name;self.banks=2 if name=='typed_local_poly'else 1;self.width=5 if self.banks==2 else 10;self.allowed=np.array(POLY if 'poly'in name else RAW);self.rng=np.random.default_rng(seed);self.support=np.stack([np.stack([self.rng.choice(self.allowed,self.width,replace=False)for _ in range(D)])for _ in range(self.banks)]);self.v=np.zeros((self.banks,D,self.width));self.corr=np.zeros((self.banks,D,P));self.path=0.;self.writes=0;self.left=np.zeros((D,2));self.right=self.rng.normal(size=(2,32))*.1
  if self.name!='rank2_raw':self.init_zero(0,init)
 def init_zero(self,bank,rows):
  require(np.count_nonzero(self.v[bank])==0,'initialize only inactive zero bank');x=np.array([r['library']for r in rows]);y=np.array([r['y']for r in rows]);stat=y.T@x
  if self.name=='shared_dense_raw':
   extra=[j for j in self.allowed[np.argsort(np.sum(np.abs(stat[:,self.allowed]),axis=0))[::-1]]if j not in range(8)][:2];self.support[bank,:]=list(range(8))+extra
  elif self.name=='shared_dense_poly':self.support[bank,:]=self.allowed[np.argsort(np.sum(np.abs(stat[:,self.allowed]),axis=0))[-self.width:]]
  else:
   for i in range(D):self.support[bank,i]=self.allowed[np.argsort(np.abs(stat[i,self.allowed]))[-self.width:]]
 def matrix(self):
  if self.name=='rank2_raw':
   m=np.zeros((1,D,P));m[0][:,list(RAW)]=self.left@self.right;return m
  m=np.zeros((self.banks,D,P));np.put_along_axis(m,self.support,self.v,axis=2);return m
 def predict(self,x,context):
  if self.name=='rank2_raw':return self.left@(self.right@x[list(RAW)])
  pp=np.sum(self.v*x[self.support],axis=2);return None if self.banks==2 and context is None else pp[0 if self.banks==1 else context]
 def write(self,x,y,context):
  b=0 if self.banks==1 else context;old=self.matrix();p=self.predict(x,context);e=logistic(y,p);outer=np.outer(e,x);self.corr[b]+=outer
  if self.name=='rank2_raw':
   xr=x[list(RAW)];dl=np.outer(e,self.right@xr);dr=np.outer(self.left.T@e,xr);base=self.left@self.right;make=lambda t:(self.left+t*dl)@(self.right+t*dr);t=step_scale(make,base,DOSE);self.left+=t*dl;self.right+=t*dr
  else:
   dv=np.take_along_axis(outer,self.support[b],axis=1);n=np.linalg.norm(dv);require(n>1e-14,'observed relation nonzero gradient');self.v[b]+=DOSE*dv/n
  dose=float(np.linalg.norm(self.matrix()-old));require(abs(dose-DOSE)<2e-9,'actual represented matched write');self.path+=dose;self.writes+=1;return dose
 def adapt(self,phase,context):
  old=self.matrix();changes=[];enabled=self.name in ('adaptive_raw','adaptive_poly','typed_local_poly','deranged_poly')or(self.name=='frozen_poly'and phase==0)
  if enabled:
   b=0 if self.banks==1 else context
   for i in range(D):
    k=int(np.argmin(np.abs(self.v[b,i])));prev=int(self.support[b,i,k]);used=set(self.support[b,i]);new=max((j for j in self.allowed if j not in used),key=lambda j:abs(self.corr[b,i,j]));v=float(self.v[b,i,k]);
    if abs(v)<=.025 and abs(self.corr[b,i,new])>1.15*abs(self.corr[b,i,prev]):self.support[b,i,k]=new;self.v[b,i,k]=0;changes.append((b,i,prev,int(new),v))
  self.corr.fill(0);d=float(np.linalg.norm(self.matrix()-old));self.path+=d;return d,changes
 def radial(self,d):
  old=self.matrix();n=float(np.linalg.norm(old))
  if d<=1e-14:return 0.
  require(n>d,'matched structural path infeasible')
  if self.name=='rank2_raw':self.left*=1-d/n
  else:self.v*=1-d/n
  real=float(np.linalg.norm(self.matrix()-old));require(abs(real-d)<1e-12,'actual radial matched structural path');self.path+=real;return real

def frozen_predict(matrix,raw):
 x,ctx=lib(raw);b=0 if len(matrix)==1 else ctx;return None if b is None else matrix[b]@x

def observe(matrix,rows,missing=False):
 out=[]
 for r in rows:
  raw='Unknown file: '+r['first'].split(' file: ',1)[1]if missing else r['first'];p=frozen_predict(matrix,raw);t=np.array(r['y']);ok=bool(p is not None and np.all(p*t>1e-8));conf=float(np.min(np.abs(p)))if p is not None else -1.;out.append(dict(id=r['id'],domain=r['domain'],group=r['group'],correct=ok,confidence=conf,prediction=p.tolist()if p is not None else None))
 return out

def threshold(rows,quality):
 if not quality or not rows:return None,dict(qualified=False,reason='missing source quality')
 vals=[r['confidence']for r in rows if r['confidence']>=0]
 if not vals:return None,dict(qualified=False,reason='missing authority')
 options=[]
 for q in QS:
  t=float(np.quantile(vals,q));groups=collections.defaultdict(list)
  for r in rows:groups[(r['domain'],r['group'])].append(r)
  z={f'{d}-{g}':dict(n=len(v),authorized=sum(x['confidence']>=t for x in v),correct=sum(x['confidence']>=t and x['correct']for x in v))for(d,g),v in groups.items()};valid=all(a['authorized']/a['n']>=.8 and a['correct']/max(1,a['authorized'])>=.9 for a in z.values());options.append(dict(threshold=t,qualified=valid,groups=z,authorized=sum(a['authorized']for a in z.values()),correct=sum(a['correct']for a in z.values()),min_group_accuracy=min(a['correct']/max(1,a['authorized'])for a in z.values())))
 valid=[r for r in options if r['qualified']];best=max(valid,key=lambda r:(r['correct'],r['authorized'],r['min_group_accuracy'],-r['threshold']))if valid else None;return(best['threshold']if best else None,dict(qualified=best is not None,selected=best,options=options))

def mark(rows,t):
 return [dict(r,authorized=t is not None and r['confidence']>=t)for r in rows]
def summarize(rows):return dict(n=len(rows),raw_correct=sum(r['correct']for r in rows),authorized=sum(r['authorized']for r in rows),authorized_correct=sum(r['authorized']and r['correct']for r in rows),false_confident_incorrect=sum(r['authorized']and not r['correct']for r in rows))
def retention(before,after,domain):
 b={r['id']:r for r in before if r['domain']==domain and r['authorized']and r['correct']};a={r['id']:r for r in after};kept=[k for k in b if k in a and a[k]['authorized']and a[k]['correct']];return dict(old_correct=len(b),retained=len(kept),lost=[k for k in b if k not in kept])

def run(seed,world,rows,order,emit):
 fit=[r for r in rows if r['split']=='fit'];cal=[r for r in rows if r['split']=='cal'];held=[r for r in rows if r['split']=='held'];conflicts=collections.defaultdict(set)
 for r in fit:conflicts[r['first']].add(tuple(r['y']))
 conflict=sum(len(v)>1 for v in conflicts.values())/len(conflicts);quality=conflict<=.10;models={m:Family(m,seed+100,[r for r in fit if r['domain']==order[0]])for m in FAMILIES};rng=np.random.default_rng(seed+800+order[0]);frozen={};gates={};choice=[];fixedchoice=None;calpan={}
 for ph,ctx in enumerate(order):
  cohort=[r for r in fit if r['domain']==ctx];deranged={r['id']:cohort[(i+1)%len(cohort)]for i,r in enumerate(cohort)}
  if ph==1:models['typed_local_poly'].init_zero(ctx,cohort)
  elif ctx==1:
   # Initial typed branch1 instead of branch0; avoid giving bank0 future data.
   typed=models['typed_local_poly'];typed.support[1]=typed.support[0].copy()
  for epoch in range(EPOCHS):
   for i in rng.permutation(len(cohort)):
    r=cohort[i];x=np.array(r['library']);y=np.array(r['y'])
    for m,b in models.items():
     target=deranged[r['id']]if m=='deranged_poly'else r;d=b.write(x,np.array(target['y']),ctx);emit(dict(kind='write',seed=seed,world=world,order=order,phase=ph,epoch=epoch,mode=m,source=r['id'],target_source=target['id'],dose=d,matrix_sha=digest(b.matrix())))
   struct={m:b.adapt(ph,ctx)for m,b in models.items()};mx=max(d for d,_ in struct.values());
   for m,b in models.items():
    d,z=struct[m];extra=b.radial(mx-d);emit(dict(kind='structure',seed=seed,world=world,order=order,phase=ph,epoch=epoch,mode=m,prune=d,radial=extra,matched_path=mx,changes=z,matrix_sha=digest(b.matrix())))
  cohortcal=[r for r in cal if r['domain']in order[:ph+1]];candidates=[]
  for m,b in models.items():
   matrix=b.matrix().copy();frozen[m,ph]=matrix;q=observe(matrix,cohortcal);qm=observe(matrix,cohortcal,True);t,g=threshold(q,quality);tm,gm=threshold(qm,quality);marked=mark(q,t);calpan[m,ph]=marked;old=None
   if ph==1 and choice[0]is not None:old=retention(calpan[choice[0],0],marked,order[0]);g['retention_pass']=bool(old['old_correct']>0 and old['retained']/old['old_correct']>=.9)
   eligible=m in DEPLOY and g['qualified']and (old is None or g['retention_pass']);gates[m,ph]=(t,tm,g,gm,eligible);emit(dict(kind='cal_family',seed=seed,world=world,order=order,phase=ph,mode=m,gate=g,missing_gate=gm,eligible=eligible,retention_against_selected_A=old,cal=marked,missing_cal=mark(qm,tm),matrix=matrix.tolist(),path=b.path,writes=b.writes,parameters=80,weight_mac=80,feature_multiplies=176))
   if eligible:
    z=g['selected'];candidates.append((z['correct'],z['authorized'],z['min_group_accuracy'],-DEPLOY.index(m),m))
  selected=max(candidates)[-1]if candidates else None;choice.append(selected)
  if ph==0:fixedchoice=selected
  emit(dict(kind='controller_gate',seed=seed,world=world,order=order,phase=ph,selected=selected,fixed_selected=fixedchoice,conflict_fraction=conflict,candidates=candidates))
 # Held observations only after both phase gates were frozen. No held selection.
 summaries={};predout={}
 for ph in (0,1):
  hr=[r for r in held if r['domain']in order[:ph+1]];predout[ph]={}
  for m in (*FAMILIES,'controller','frozen_family_controller'):
   k=choice[ph]if m=='controller'else fixedchoice if m=='frozen_family_controller'else m
   if k is None:pr=[dict(id=r['id'],domain=r['domain'],group=r['group'],correct=False,confidence=-1,prediction=None,authorized=False)for r in hr];pm=pr.copy()
   else:
    t,tm,g,gm,eligible=gates[k,ph];# fixed controller also fails closed when current family gate fails
    if m in ('controller','frozen_family_controller')and not eligible:t=None;tm=None
    pr=mark(observe(frozen[k,ph],hr),t);pm=mark(observe(frozen[k,ph],hr,True),tm)
   predout[ph][m]=(pr,pm);summaries[f'{ph}-{m}']=dict(normal=summarize(pr),missing=summarize(pm),selected=k)
   if ph==1:summaries[f'{ph}-{m}']['old_retention']=retention(predout[0][m][0],pr,order[0])
 emit(dict(kind='held_after_gates',seed=seed,world=world,order=order,choices=choice,summary=summaries,predictions=predout));return dict(seed=seed,world=world,order=order,choices=choice,conflict_fraction=conflict,summary=summaries)

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False);f=gzip.GzipFile(filename='',mode='wb',fileobj=(out/'receipts.jsonl.gz').open('wb'),mtime=0);results=[]
 def emit(r):f.write((canonical(r)+'\n').encode())
 for seed in SEEDS:
  for world in WORLDS:
   rows=data(seed,world);(out/f'{seed}_{world}_sources.json').write_text(canonical(rows)+'\n')
   for order in ((0,1),(1,0)):
    try:results.append(run(seed,world,rows,order,emit))
    except RuntimeError as err:emit(dict(kind='abstain',seed=seed,world=world,order=order,reason=str(err)));results.append(dict(seed=seed,world=world,order=order,abstain=str(err)))
 f.close();(out/'summary.json').write_text(canonical(results)+'\n')
if __name__=='__main__':main()
