import argparse,json,time
from pathlib import Path
import numpy as np
from ..hkb.bound_world import HOME,ROLES,paired,read_packet
from ..hkb.body import KnowledgeBody
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave17_junction.benchmark import FACETS
from ..blue_wave17_junction.junction import fit,infer
from ..blue_wave17_hypergraph.hypergraph import observations
from .compact import compile
from .extend import append

def fixture(seed,kind,n=144,m=72,n2=96,m2=48,h=48):
 rng=np.random.default_rng(seed);dims=rng.permutation(len(FACETS));sizes=(n,m,n2,m2,h,h);ids=[f'entity-{i:08x}'for i in rng.permutation(sum(sizes))];x=rng.integers(0,3,size=(sum(sizes),len(FACETS)));boundary=n+m;end=n+m+n2+m2;old_ranges=np.r_[0:boundary,end:end+h];new_ranges=np.r_[boundary:end,end+h:end+2*h]
 if kind=='balanced':
  offset=0
  for nrows in sizes:
   grid=np.array([(a,b)for a in range(3)for b in range(3)]);v=np.tile(grid,(int(np.ceil(nrows/9)),1))[:nrows];rng.shuffle(v);x[offset:offset+nrows,dims[:2]]=v;offset+=nrows
 for a,b,c in zip(dims[:-2],dims[1:-1],dims[2:]):
  x[:,c]=(x[:,a]+x[:,b])%3
  if kind=='shift':x[new_ranges,c]=(x[new_ranges,c]+1)%3
  if kind=='noisy':
   bad=rng.random(len(x))<.08;x[bad,c]=(x[bad,c]+rng.integers(1,3,size=bad.sum()))%3
 def packets(begin,stop,fit_end):
  q=[];ps=[]
  for i in range(begin,stop):
   who=ids[i];state={f:tuple(float(j==int(z))for j in range(3))for f,z in zip(FACETS,x[i])};part='fit'if i<fit_end else 'validate'
   for k in ('a','b'):ps.append(paired('event-'+who,f'source-{who}-{k}',part,who,'sense','sensor',{},state))
   q.append(read_packet(who))
  return tuple(ps),tuple(q[:fit_end-begin]),tuple(q[fit_end-begin:])
 # Future identities are reserved but carry no facts before append.
 body=KnowledgeBody('append-source',ids[:end]+['sensor'],{'sense':ROLES},deep_limit=4096);p,fq,cq=packets(0,boundary,n)
 for r in p:body.write(r)
 owner=ExperienceCore(body,'append-owner',scope=HOME[0]);npk,nf,nc=packets(boundary,end,boundary+n2)
 def held(a,b):
  body=KnowledgeBody('held-source',ids[a:b]+['sensor'],{'sense':ROLES},deep_limit=4096);p,_,q=packets(a,b,a)
  for r in p:body.write(r)
  return ExperienceCore(body,'held-owner',scope=HOME[0]),q
 return owner,fq,cq,npk,nf,nc,held(end,end+h),held(end+h,end+2*h)

def metrics(owner,model,held,seed):
 obs=observations(*held,FACETS,'validate');rng=np.random.default_rng(seed);m=dict(n=len(obs),correct=0,refused=0,nll=0.)
 for i,r in enumerate(obs):
  hidden=tuple(sorted(map(int,rng.choice(len(FACETS),1+i%3,replace=False))));targets=tuple(FACETS[j]for j in hidden);cue={f:v for j,(f,v)in enumerate(zip(FACETS,r.labels))if j not in hidden};y=tuple(r.labels[j]for j in hidden);st,p,_=infer(owner,model,cue,targets,location=r.location)
  if p is None:m['refused']+=1;m['nll']+=len(hidden)*float(np.log(3));continue
  m['nll']-=float(np.log(p[y]));top=np.isclose(p,p.max(),rtol=0,atol=1e-12);m['correct']+=int(top[y] and top.sum()==1)
 return m

def run(seed,kind):
 old,fq,cq,p,nf,nc,h0,h1=fixture(seed,kind);_,models,cal=fit(old,fq,cq,FACETS);m=models['junction'];tr=compile(old,m,fq,cq);pre=(metrics(old,m,h0,seed),metrics(old,m,h1,seed+7));new=ExperienceCore.restore(old.snapshot());t=time.perf_counter()
 for start in range(0,len(p),256):new.revise(p[start:start+256],expected_digest=new.digest())
 owner_ms=(time.perf_counter()-t)*1e3;t=time.perf_counter()
 try:
  x,r=append(new,tr,fq,cq,nf,nc);post=(metrics(new,x.model,h0,seed),metrics(new,x.model,h1,seed+7));status='admitted';report=r
 except ValueError as e:post=None;status='refused';report={'reason':str(e),**getattr(e,'receipt',{})}
 return dict(seed=seed,kind=kind,status=status,receipt=report,pre=pre,post=post,owner_revision_ms=owner_ms,append_ms=(time.perf_counter()-t)*1e3,old_owner_unchanged=m.current(old),new_owner_diff=old.digest()!=new.digest(),actual_source_records=2*(144+72+96+48+96),native_ticks=0)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();rows=[]
 for seed in (11903,11909,11923):
  for kind in ('balanced','stable','noisy','shift'):
   r=run(seed,kind);rows.append(r);print(seed,kind,r['status'],r['receipt'],flush=True);Path(a.out).write_text(json.dumps(rows,indent=2))
