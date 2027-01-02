"""Nonlinear local chart pairwise contrast; common derivative/Taylor errors.
All candidates exact, only prior current anchors noisy. No oracle in policy."""
import argparse,json,time
from pathlib import Path
import numpy as np
from bounds_a08 import unit,orth

def panel(seed,d,eta,L,delta,local,targets,nq,ncand):
    rng=np.random.default_rng(seed)
    P,A,B=[orth(rng,d) for _ in range(3)]
    x0=rng.normal(size=d)*.7
    f=lambda x:x@A+L*np.sin(x@B)
    k=d//2; X=P[:k]
    z=rng.normal(size=(nq,d))
    if local:z[:,k:]*=.025
    q=unit(z@P); F0=f(x0)
    # Independent current measurements of direction, with declared error bound.
    h=2*np.sqrt(eta/L)
    Y=(f(x0+h*X)+eta*unit(rng.normal(size=X.shape))-F0-eta*unit(rng.normal(size=(1,d)))[0])/h
    eps=L*h/2+2*eta/h; M=1+L; radTaylor=L*delta/2
    # Candidate bank independent of true answers; clustered bank is formed
    # from independent random base vectors, not query generator or oracle.
    if targets=='cluster':
        base=unit(rng.normal(size=(ncand//4,d)))
        y=unit(np.repeat(base,4,axis=0)+.025*rng.normal(size=(ncand,d)))
    else:y=unit(rng.normal(size=(ncand,d)))
    truthvec=(f(x0+delta*q)-F0)/delta
    truth=truthvec@y.T
    a=q@X.T; c=a@Y
    residual=np.linalg.norm(q-a@X,axis=1)
    sr=eps*np.sum(abs(a),axis=1)+radTaylor
    # Unit y bound uses projection under norm M and common direction errors.
    # X is exactly orthonormal, hence be=eps sqrt(k) and c is projected center.
    def radius(y):
        b=y@Y.T
        lb=np.maximum(0,np.linalg.norm(b,axis=-1)-eps*np.sqrt(k))
        if np.any(lb>M+1e-9):raise ValueError('incompatible declared norm/noise')
        return np.sqrt(np.maximum(0,M*M-np.minimum(M,lb)**2))
    t=time.perf_counter()
    center=c@y.T
    rad=sr[:,None]+residual[:,None]*radius(y)[None,:]
    lo,hi=center-rad,center+rad
    # candidate winner selection frozen across policies
    w=lo.argmax(axis=1)
    row=np.arange(nq)
    resolved=lo[row,w,None]>hi
    resolved[row,w]=True
    independent=resolved.all(axis=1)
    result={}
    boundviol=np.count_nonzero((truth<lo-1e-10)|(truth>hi+1e-10))
    def record(name,accept,work,viol,ms):
        result[name]=dict(n=nq,cert=int(accept.sum()),wrong=int(np.count_nonzero(accept&(w!=truth.argmax(axis=1)))),pair_comparisons=int(work),bound_viol=int(viol),ms=ms)
    initial_ms=(time.perf_counter()-t)*1e3
    record('independent',independent,0,boundviol,initial_ms)
    allpairs=~np.eye(ncand,dtype=bool)[w]
    def pairs(mask):
        i,j=np.where(mask)
        diff=y[w[i]]-y[j]; length=np.linalg.norm(diff,axis=1)
        # Equality cannot qualify a unique winner; keep lower bound exactly 0.
        v=np.divide(diff,length[:,None],out=np.zeros_like(diff),where=length[:,None]>0)
        margin=np.sum(c[i]*v,axis=1)
        rr=sr[i]+residual[i]*radius(v)
        lb=length*(margin-rr); ub=length*(margin+rr)
        oracle=truth[i,w[i]]-truth[i,j]
        viol=np.count_nonzero((oracle<lb-1e-10)|(oracle>ub+1e-10))
        return i,j,lb,viol
    t=time.perf_counter();i,j,lb,v=pairs(allpairs)
    ok=np.ones((nq,ncand),bool);ok[i,j]=lb>0
    full=(resolved|ok).all(axis=1)
    record('full',full,len(i),v+boundviol,initial_ms+(time.perf_counter()-t)*1e3)
    t=time.perf_counter();i,j,lb,v=pairs(~resolved)
    ok2=resolved.copy();ok2[i,j]=lb>0
    cascade=ok2.all(axis=1)
    record('cascade',cascade,len(i),v+boundviol,initial_ms+(time.perf_counter()-t)*1e3)
    assert np.array_equal(full,cascade)
    return dict(seed=seed,d=d,eta=eta,L=L,delta=delta,local=local,targets=targets,reads=k+1,result=result)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=[1601,1607,1609,1613])
    p.add_argument('--dims',type=int,nargs='+',default=[16,64])
    p.add_argument('--nq',type=int,default=128)
    p.add_argument('--ncand',type=int,default=128)
    p.add_argument('--output',default='result.json')
    a=p.parse_args()
    res=[panel(s,d,e,L,de,l,t,a.nq,a.ncand) for s in a.seeds for d in a.dims for e in [1e-4,.001,.01] for L in [.2,1.] for de in [.02,.1] for l in [True,False] for t in ['random','cluster']]
    Path(a.output).write_text(json.dumps(res,indent=2))
    for target in ['random','cluster']:
        for local in [True,False]:
            for e in [1e-4,.001,.01]:
                b=[r['result'] for r in res if r['targets']==target and r['local']==local and r['eta']==e]
                print(target,local,e,{m:tuple(round(sum(x[m][key] for x in b),2) for key in ['n','cert','wrong','pair_comparisons','bound_viol','ms']) for m in b[0]})
    print('panels',len(res),'query count per policy',sum(r['result']['full']['n'] for r in res),'new measurement rows',sum(r['reads'] for r in res))
if __name__=='__main__':main()
