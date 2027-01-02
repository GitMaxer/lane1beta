import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,json,time,hashlib
from pathlib import Path
def orth(rng,d):
    q,r=np.linalg.qr(rng.normal(size=(d,d)));return q*np.sign(np.diag(r))
def norm(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-15)
def route(links,d):
    C=np.eye(d);conditions=[]
    for A,B in links:
        assert np.allclose(A@A.T,np.eye(len(A)),atol=1e-10) and np.allclose(B@B.T,np.eye(len(B)),atol=1e-10)
        conditions.append(C@(np.eye(d)-A.T@A)); C=C@A.T@B
    u,s,_=np.linalg.svd(np.concatenate(conditions,axis=1),full_matrices=False)
    W=u[:,s<1e-9].T; Z=W@C
    assert np.allclose(W@W.T,np.eye(len(W)),atol=1e-9) and np.allclose(Z@Z.T,np.eye(len(Z)),atol=1e-9)
    return W,Z
def union(routes):
    A=np.concatenate([a for a,b in routes],axis=0); B=np.concatenate([b for a,b in routes],axis=0)
    err=float(np.max(abs(A@A.T-B@B.T))) if len(A) else 0.
    if err>1e-9:return None,err
    u,s,vt=np.linalg.svd(A,full_matrices=False);m=s>1e-9;W=vt[m];Z=(u[:,m].T@B)/s[m,None]
    if not np.allclose(Z@Z.T,np.eye(len(Z)),atol=1e-8):return None,err
    return (W,Z),err
def read(frame,q,target,actual):
    n=len(q);truth=actual.argmax(1)
    if frame is None:return dict(rank=0,n=n,correct=0,accepted=0,wrong=0,bound_violations=0,refused=True)
    A,B=frame; aa=q@A.T;bb=target@B.T
    mid=aa@bb.T
    r1=np.sqrt(np.maximum(0,1-np.sum(aa*aa,axis=1)));r2=np.sqrt(np.maximum(0,1-np.sum(bb*bb,axis=1)))
    rad=r1[:,None]*r2[None,:]
    lo=mid-rad;hi=mid+rad;pred=mid.argmax(1); ix=np.arange(n);other=hi.copy();other[ix,pred]=-np.inf
    admit=lo[ix,pred]>other.max(1)+1e-8
    return dict(rank=len(A),n=n,correct=int((pred==truth).sum()),accepted=int(admit.sum()),wrong=int((admit&(pred!=truth)).sum()),bound_violations=int(((actual<lo-1e-7)|(actual>hi+1e-7)).sum()),refused=False)
def panel(seed,d,mode,kind,n=128,m=256):
    rng=np.random.default_rng(seed); basis=orth(rng,d); RS=[orth(rng,d) for _ in range(5)]
    # shared quarter on all routes, private quarter per route, first two paths combined covers 3/4; third overlaps and completes.
    common=np.arange(d//4); private=[np.arange(d//4,d//2),np.arange(d//2,3*d//4),np.arange(3*d//4,d)]
    t=RS[4]; stale=orth(rng,d)
    frames=[]
    for p in range(3):
        base=np.r_[common,private[p]]
        other=np.setdiff1d(np.arange(d),base);rng.shuffle(other)
        a=np.r_[base,other[:len(other)//2]]; b=np.r_[base,other[len(other)//2:]]
        dst=t
        if mode=='one_stale' and p==1:dst=stale
        if mode=='shared_stale':dst=stale
        frames.append(route([(basis[a]@RS[0],basis[a]@RS[p+1]),(basis[b]@RS[p+1],basis[b]@dst)],d))
    merged,err=union(frames)
    c=norm(rng.normal(size=(m,d)));target=c@t
    qcoeff=rng.normal(size=(n,d))
    if kind=='localized':
        # query supports common + two private zones, not necessarily one route.
        qcoeff[:,3*d//4:]*=.01
    latent=norm(qcoeff@basis);q=latent@RS[0];actual=latent@c.T
    z={str(i):read(f,q,target,actual) for i,f in enumerate(frames)}
    z['union']=read(merged,q,target,actual)
    z['union2']=read(union(frames[:2])[0],q,target,actual)
    # best isolated route certificate (predefine select based on source known energy, no target label)
    energies=np.stack([np.sum((q@f[0].T)**2,axis=1) for f in frames],axis=1)
    selected=energies.argmax(1);acc=accepted=wrong=viol=0
    for i,f in enumerate(frames):
        ix=np.flatnonzero(selected==i);r=read(f,q[ix],target,actual[ix]);acc+=r['correct'];accepted+=r['accepted'];wrong+=r['wrong'];viol+=r['bound_violations']
    z['selected']=dict(n=n,correct=acc,accepted=accepted,wrong=wrong,bound_violations=viol)
    return dict(seed=seed,d=d,mode=mode,kind=kind,gram_error=err,arms=z)
if __name__=='__main__':
    rows=[]
    for seed in range(6):
     for d in [16,64]:
      for mode in ['current','one_stale','shared_stale']:
       for kind in ['dense','localized']:
        p=panel(20270702+seed,d,mode,kind)
        if mode=='current':
          assert all(x['wrong']==0 and x['bound_violations']==0 for x in p['arms'].values())
          assert p['arms']['union']['rank']==d and p['arms']['union']['accepted']==p['arms']['union']['n']
        if mode=='one_stale':assert p['arms']['union']['refused']
        rows.append(p)
    Path('a06_result.json').write_text(json.dumps(dict(protocol='A06',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),panels=rows),indent=2))
    for mode in ['current','one_stale','shared_stale']:
      rr=[p for p in rows if p['mode']==mode]
      print(mode,{a:{k:sum(p['arms'][a][k] for p in rr) for k in ['n','correct','accepted','wrong','bound_violations']} for a in ['selected','union2','union']})
