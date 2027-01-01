import json,sys,hashlib,itertools
from pathlib import Path
import numpy as np
from balanced_scalar_hdc import ScalarPairCode,random_endpoints

def norm(x):return x/np.linalg.norm(x,axis=1,keepdims=True).clip(min=1e-30)
def levels(x,lo,hi,q):
    valid=np.all((x>=lo)&(x<=hi),axis=1)
    z=(x[valid]-lo)/(hi-lo);k=np.rint(z*q).astype(int);return z,k,valid
def score(x,query,stored,ideal):
    s=query@stored.T;i,j=np.where(~np.eye(len(x),dtype=bool));dr=s[i,j]-ideal[i,j]
    np.fill_diagonal(s,-np.inf)
    direct=1-np.mean(abs(x[:,None,:]-x[None,:,:]),axis=-1);np.fill_diagonal(direct,-np.inf)
    ix=np.argpartition(s,-5,axis=1)[:,-5:];cut=np.partition(direct,-5,axis=1)[:,-5];val=direct[np.arange(len(x))[:,None],ix]
    return dict(pairs=len(i),rmse=float(np.sqrt(np.mean(dr**2))),max_error=float(np.max(abs(dr))),top5_in_direct_threshold=int(np.sum(val>=cut[:,None]-1e-12)),top5_n=5*len(x),mean_distance_excess=float(np.maximum(0,cut[:,None]-val).mean()))
def run(x,lo,hi,d,q,seed):
    z,k,valid=levels(x,lo,hi,q)
    ideal=1-np.mean(abs(k[:,None,:]-k[None,:,:])/q,axis=-1)
    out={}
    for layout,mode in itertools.product(('disjoint','shared'),('paired','random')):
        n=d//2 if layout=='disjoint'else d
        books=[]
        for j in range(2):
            s=seed+100*j
            if mode=='paired':
                enc=ScalarPairCode(n,q,s);books.append(np.stack([enc.encode(i)for i in range(q+1)]))
            else:books.append(random_endpoints(n,q,s))
        g=np.random.default_rng(seed+51);sign=g.choice([-1.,1.],(2,n))
        roles=[books[j][k[:,j]].astype(np.float64)*sign[j] for j in range(2)]
        if layout=='disjoint':v=np.concatenate(roles,axis=1)
        else:v=roles[0]+roles[1]
        stored=norm(v);noise=[]
        for role in roles:
            a=role.copy()
            for row in a:row[g.choice(n,max(1,round(n*.02)),replace=False)]*=-1
            noise.append(a)
        query=norm(np.concatenate(noise,axis=1)if layout=='disjoint'else noise[0]+noise[1])
        out[layout+'_'+mode]=dict(clean=score(z,stored,stored,ideal),noisy=score(z,query,stored,ideal),
                                  logical_record_bytes=(d+7)//8 if layout=='disjoint'else d)
    return dict(d=d,q=q,accepted=int(valid.sum()),refused=int((~valid).sum()),levels=[len(np.unique(k[:,j]))for j in range(2)],rows=out)
if __name__=='__main__':
    raw=Path(sys.argv[1]).read_bytes();doc=json.loads(raw);a,b=doc['rows'];train=np.array(a['samples'])[:96];test=np.array(b['samples'])
    lo=train.min(0);hi=train.max(0);margin=(hi-lo)*.1
    pars={'broad':(np.array([.1,0.]),np.array([2.,1.])), 'calibrated':(lo-margin,hi+margin)}
    out=[]
    for mode,(l,h)in pars.items():
        for d,q,seed in itertools.product((512,4096),(64,256),(11801,11803)):
            r=run(test,l,h,d,q,seed);r.update(range=mode,seed=seed,lo=l.tolist(),hi=h.tolist());out.append(r)
    Path(sys.argv[2]).write_text(json.dumps(dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),calibration_seed=a['seed'],held_seed=b['seed'],rows=out),indent=2)+'\n')
