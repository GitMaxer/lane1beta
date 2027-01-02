"""Local nonlinear trajectory read under honest Hessian bound and noisy current anchors.
Finite difference steps are selected by proven error envelope, not outcome."""
import argparse,json,time
from pathlib import Path
import numpy as np
from bounds_a08 import unit,orth,assess
from metric_a14 import interval

def panel(seed,d,eta,curv,delta,local,nq,ncand,targets):
    rng=np.random.default_rng(seed)
    P=orth(rng,d);A=orth(rng,d);B=orth(rng,d)
    x0=rng.normal(size=d)*.7
    f=lambda x:x@A+curv*np.sin(x@B)
    L=curv;M=1+curv
    F0=f(x0)
    k=d//2
    X=P[:k]
    z=rng.normal(size=(nq,d))
    if local:z[:,k:]*=.025
    q=unit(z@P)
    truthvec=(f(x0+delta*q)-F0)/delta
    y=unit(rng.normal(size=(ncand,d)))
    if targets=='near':y[:nq]=unit(unit(truthvec)+.06*rng.normal(size=(nq,d)))
    truth=truthvec@y.T
    # matched error directions across h, bounded noise magnitude same
    noise0=unit(rng.normal(size=(1,d)))[0]*eta
    noise=unit(rng.normal(size=X.shape))*eta
    methods={'h001':.01,'h01':.1,'h05':.5,'balanced':2*np.sqrt(eta/L) if eta>0 else .001}
    result={}
    for name,h in methods.items():
        t=time.perf_counter()
        Y=(f(x0+h*X)+noise-F0-noise0)/h
        bound=L*h/2+2*eta/h
        lo,hi=interval(X,Y,q,y,M,0,bound,0,0,'general')
        # f(x0+δq)-f(x0) over δ differs from Jq by at most Lδ/2.
        rad=L*delta/2
        a=assess(lo-rad,hi+rad,truth)
        a.update(h=h,bound=bound,reads=k+1,ms=(time.perf_counter()-t)*1e3)
        result[name]=a
        if name=='balanced':
            # Invalid ablation: ignore Taylor remainder in actual movement.
            bad=assess(lo,hi,truth);bad.update(h=h,bound=bound,reads=k+1,ms=0.)
            result['ignore_remainder']=bad
    return dict(seed=seed,d=d,eta=eta,curv=curv,delta=delta,local=local,targets=targets,result=result)

def main():
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[1501,1511,1513,1523]);p.add_argument('--dims',type=int,nargs='+',default=[16,64]);p.add_argument('--nq',type=int,default=128);p.add_argument('--ncand',type=int,default=256);p.add_argument('--output',default='result.json');a=p.parse_args()
 res=[panel(s,d,e,L,de,l,a.nq,a.ncand,t) for s in a.seeds for d in a.dims for e in [.0001,.001,.01] for L in [.2,1.] for de in [.02,.1,.5] for l in [True,False] for t in ['random','near']]
 Path(a.output).write_text(json.dumps(res,indent=2))
 for e in [.0001,.001,.01]:
  for L in [.2,1.]:
   for de in [.02,.1,.5]:
    v=[b['result'] for b in res if b['eta']==e and b['curv']==L and b['delta']==de and b['local']]
    print(e,L,de,{m:tuple(sum(x[m][key] for x in v) for key in ['n','cert','wrong','bound_viol']) for m in v[0]})
 print('panels',len(res),'query count per policy',sum(b['result']['balanced']['n'] for b in res))
if __name__=='__main__':main()
