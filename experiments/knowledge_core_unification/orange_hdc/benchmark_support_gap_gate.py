import json,sys,hashlib,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
import interval_credit as ic
from max_support_credit import max_support
from support_gap_gate import upper
PEER='1fc0392638163274bada334d3c022c85d0a0a59bbf9bea246a8cf97f763bb741'

def row(q):
 z=next((x for x in q['rows']if x['position']==0 and x.get('eventful')and 'feature'in x),None)
 if z is None:return None
 a=np.asarray(z['feature'],dtype=np.float32);assert data_sha256(torch.from_numpy(a))==z['feature_sha'];return a,int(z['target'])

def run(p):
 raw=p.read_bytes();r=json.loads(raw);assert r['status']=='complete';out=[];v=50257
 for arm,a in r['arms'].items():
  z=a['evaluations']['B3'];old=[row(z[s])for s in r['A']];new=[row(z[s])for s in r['B']];old=[x for x in old if x];new=[x for x in new if x];X=np.ascontiguousarray([x[0]for x in old],dtype=np.float32);T=np.asarray([x[1]for x in old],dtype=np.int64);rgen=np.random.default_rng(r['seed']+len(arm)+9550);
  for i,(x,target)in enumerate(new):
   for margin in(.002,.02,.1):
    S=rgen.normal(0,.1,(len(X),v)).astype(np.float32);anchor=np.full(len(X),margin*2,dtype=np.float64)
    for j,t in enumerate(T):S[j,t]=S[j].max()+margin
    newscore=rgen.normal(0,.1,v);e=-np.exp(newscore-newscore.max());e/=(-e.sum());e[target]+=1.;e=np.ascontiguousarray(e,dtype=np.float32);gain=.05;m,f,ok=ic.prepare(X,S,T,anchor,x,e,gain);A,l,u,_=ic.intervals(X,S,T,e,gain,f,ok);Q=ic.span_basis(A);xx=x.astype(np.float64);mean=X.astype(np.float64).mean(0);mean/=np.linalg.norm(mean);raws={'raw':xx,'radial':xx*ic.radial(A,l,u,xx),'mean':xx-mean*(mean@xx),'full':xx-Q@(Q.T@xx)};t=time.perf_counter();z0,_=ic.project_closest(A,l,u,xx);comp,_=ic.null_compensate(A,l,u,Q,xx,z0);raws.update(closest=z0,compensated=comp);base_sec=time.perf_counter()-t;cert={}
    for name,y in raws.items():
     yy=np.asarray(y,dtype=np.float32)if name=='raw'else ic.certify_ideal(X,S,T,e,gain,f,ok,A,l,u,xx,y)[0];cert[name]=yy
    best=max((k for k in cert if k!='raw'),key=lambda k:float(xx@cert[k].astype(np.float64)));lo_align=float(xx@cert[best].astype(np.float64)/(xx@xx));t=time.perf_counter();hi,dual=upper(A,l,u,xx,cert[best].astype(np.float64));dual_s=time.perf_counter()-t;t=time.perf_counter();y,receipt=max_support(A,l,u,xx,cert[best].astype(np.float64));ys,status=ic.certify_ideal(X,S,T,e,gain,f,ok,A,l,u,xx,y)
    if xx@ys.astype(np.float64)<xx@cert[best].astype(np.float64):ys=cert[best];status='baseline_fallback'
    solver_s=time.perf_counter()-t;cert['maximum']=ys;metrics={}
    for name,q in cert.items():
     slack=ic.score_slack(X,S,T,e,gain,q,f,ok);nr=float(np.linalg.norm(q.astype(np.float64))/np.linalg.norm(xx));align=float(xx@q.astype(np.float64)/(xx@xx));metrics[name]=dict(slack=slack,norm_ratio=nr,alignment=align)
     if name!='raw':assert slack>=-ic.TOL and nr<=1.0000001
    opt=metrics['maximum']['alignment'];assert opt<=hi+2e-6 and lo_align<=hi+2e-6;out.append(dict(arm=arm,index=i,synthetic_margin=margin,witnesses=len(X),rank=int(Q.shape[1]),metrics=metrics,solver=receipt,status=status,solver_s=solver_s,peer_base_s=base_sec,best_baseline=best,baseline_alignment=lo_align,dual_upper=hi,dual=dual,dual_s=dual_s,skip={str(e):hi-lo_align<=e for e in (.001,.01,.05)},observed_gain=opt-lo_align))
 return dict(seed=r['seed'],source=p.name,source_sha=hashlib.sha256(raw).hexdigest(),rows=out)
if __name__=='__main__':
 assert hashlib.sha256(Path(ic.__file__).read_bytes()).hexdigest()==PEER;p=Path(sys.argv[1]);out=[run(Path(x))for x in sys.argv[2:]];p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
