import json,sys,hashlib,time,itertools
from pathlib import Path
import numpy as np
from audit_feature_blocks import raw_feature
from relation_acquisition import A
from balanced_identity_mask import design_matrix

def norm(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def bank(seed,i,d):
    return np.random.default_rng(np.random.SeedSequence([seed,i,105])).choice(np.array([-1.,1.],np.float64),(64,d))
def assign(x,seed,method):
    N,_,d=x.shape;masks=[];codes=[];prior=[];times=[]
    for i in range(N):
        q=bank(seed,i,d);t=time.perf_counter()
        if not prior or method=='fixed':j=0;m=q[j]
        else:
            pa=np.concatenate(prior,axis=0)
            b=x[i] if method=='bank_rows' else norm(x[i].mean(0,keepdims=True))
            if method=='bank_rows':c=(pa[:,None,:]*b[None,:,:]).reshape(-1,d)
            else:c=pa*b[0]
            vals=c@q.T;maxa=np.max(abs(vals),axis=0);sq=np.sum(vals*vals,axis=0);j=int(np.lexsort((np.arange(len(q)),sq,maxa))[0]);m=q[j]
            if method=='greedy_mean':
                # Separate bounded mean-only candidate; one new mask frozen before next identity.
                _,m,_=design_matrix(c,q[0],seed+i+10500,4,64)
        times.append(time.perf_counter()-t);codes.append(j);masks.append(m.copy());z=x[i]*m
        prior.append(z if method=='bank_rows' else norm(z.mean(0,keepdims=True)))
    return np.stack(masks),codes,times

def score(x,m,sample=False):
    N,k,d=x.shape;x0=x.reshape(-1,d);z=(x*m[:,None,:]).reshape(-1,d)
    inner0=np.einsum('nid,njd->nij',x,x);inner1=np.einsum('nid,njd->nij',z.reshape(N,k,d),z.reshape(N,k,d))
    assert np.max(abs(inner0-inner1))<1e-12
    gm=z@z.T;g=np.repeat(np.arange(N),k);i,j=np.triu_indices(len(z),1);v=abs(gm[i,j]);p=v[g[i]!=g[j]]
    return dict(pairs=len(p),mean_abs=float(p.mean()),p95=float(np.quantile(p,.95)),max_abs=float(p.max()),tail_gt_10=int(sum(p>.10)),tail_gt_20=int(sum(p>.20)),within_exact=True)
def panel(seed,residual,held_noise,mean,N=256):
    rng=np.random.default_rng(np.random.SeedSequence([seed,int(residual*100),int(held_noise*100)]));d=len(mean)
    identity=norm(rng.normal(size=(N,d)));base=norm(mean[None,:]+residual*identity)
    tr=norm(base[:,None,:]+.03*norm(rng.normal(size=(N,4,d))))
    he=norm(base[:,None,:]+held_noise*norm(rng.normal(size=(N,2,d))))
    result={}
    for method in('fixed','bank_mean','bank_rows'):
        m,c,t=assign(tr,seed,method);r={}
        for n in (16,64,128,256):
            r[n]=dict(train=score(tr[:n],m[:n]),held=score(he[:n],m[:n]),logical_code_bytes=n,actual_packed_mask_bytes=n*((d+7)//8),
                      cumulative_design_s=sum(t[:n]),median_design_s=float(np.median(t[:n])),unique_masks=len({x.tobytes()for x in m[:n]}))
        result[method]=r
    if residual==.35 and held_noise==.15:
        m,c,t=assign(tr[:64],seed,'greedy_mean')
        result['greedy_mean']={n:dict(train=score(tr[:n],m[:n]),held=score(he[:n],m[:n]),logical_code_bytes=n*((d+7)//8),
            cumulative_design_s=sum(t[:n]),median_design_s=float(np.median(t[:n])),unique_masks=len({x.tobytes()for x in m[:n]}))for n in(16,64)}
    return dict(seed=seed,residual=residual,held_noise=held_noise,rows=result)
if __name__=='__main__':
    dest=Path(sys.argv[1]);src=Path(sys.argv[2]);raw=src.read_bytes();doc=json.loads(raw);e=doc['arms']['typed']['evaluations']['A6']
    mean=norm(np.stack([raw_feature(e[s]['rows'][0])for s in A]).mean(0))
    out=dict(status='in_progress',source_sha=hashlib.sha256(raw).hexdigest(),rows=[])
    def save():
        t=dest.with_suffix('.tmp');t.write_text(json.dumps(out,indent=2));t.replace(dest)
    save()
    for seed in(10501,10503):
        for residual in(.1,.35,.8):
            for noise in(.05,.15):out['rows'].append(panel(seed,residual,noise,mean));save()
    out['status']='complete';save()
