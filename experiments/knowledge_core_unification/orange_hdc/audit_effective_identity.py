import json,sys,hashlib,time
from pathlib import Path
import numpy as np
from block_orthogonal import BlockOrthogonal,effective
from audit_balanced_identity_mask import rows
from relation_acquisition import A,AH,B,BH
from audit_feature_blocks import raw_feature
from benchmark_many_identity_masks import assign,score,norm

def variance_panel(a,b,seed):
    a=norm(a);b=norm(b);g=np.random.default_rng(seed);m=g.choice([-1.,1.],(256,516))
    rows=[]
    for basis in [None]+[BlockOrthogonal(seed+i+108)for i in range(4)]:
        aa=a if basis is None else basis.forward(a);bb=b if basis is None else basis.forward(b)
        c=(aa[:,None,:]*bb[None,:,:]).reshape(-1,516)
        d=c@m.T;theoretical=np.sum(c*c,axis=1)
        if basis is not None:
            inv=basis.involution(b,m[0]);assert np.max(abs(inv@inv.T-b@b.T))<1e-12
        rows.append(dict(mode='sign'if basis is None else'rotated_sign',effective_a=effective(aa).tolist(),effective_b=effective(bb).tolist(),
                         variance_mean=float(theoretical.mean()),empirical_second_moment=float(np.mean(d*d)),
                         empirical_mean_abs=float(np.mean(abs(d))),p95_abs=float(np.quantile(abs(d),.95)),max_abs=float(np.max(abs(d))),pairs=len(c)))
    return rows

def actual(path):
    raw=path.read_bytes();doc=json.loads(raw)
    if 'B_arms'in doc:
        d=doc['B_arms']['identity_context'];ev={'A6':doc['A_evaluations']['A6'],**d['evaluations']};label='identity_context';remove=True
    else:
        label='typed_sign'if 'typed_sign'in doc['arms']else'typed';ev=doc['arms'][label]['evaluations'];remove=False
    out=[]
    for ph in('A6','B1','B3'):
        x=ev[ph];inv=remove and ph!='A6';a,_=rows(x,A+AH,first=True,remove_factor=inv);b,_=rows(x,B+BH,first=True,remove_factor=inv)
        if len(a)and len(b):out.append(dict(phase=ph,rows=variance_panel(a,b,doc['seed']+10800)))
    return dict(seed=doc['seed'],arm=label,source=path.name,sha=hashlib.sha256(raw).hexdigest(),phases=out)

def synthetic(seed,residual,held_noise,mean,N=256):
    rng=np.random.default_rng(np.random.SeedSequence([seed,int(residual*100),int(held_noise*100)]));d=len(mean)
    identity=norm(rng.normal(size=(N,d)));base=norm(mean[None,:]+residual*identity)
    tr=norm(base[:,None,:]+.03*norm(rng.normal(size=(N,4,d))))
    he=norm(base[:,None,:]+held_noise*norm(rng.normal(size=(N,2,d))))
    out={}
    for mode,q in [('raw',None),('rotated',BlockOrthogonal(seed+10800))]:
        a=tr if q is None else q.forward(tr);b=he if q is None else q.forward(he)
        for method in('fixed','bank_mean'):
            m,c,t=assign(a,seed,method)
            out[mode+'_'+method]={n:dict(held=score(b[:n],m[:n]),train=score(a[:n],m[:n]),design_s=sum(t[:n]))for n in(16,64,256)}
    return dict(seed=seed,residual=residual,held_noise=held_noise,rows=out)

if __name__=='__main__':
    dest=Path(sys.argv[1]);paths=[Path(p)for p in sys.argv[2:]]
    doc=json.loads(paths[0].read_bytes());e=doc['arms']['typed']['evaluations']['A6'];mean=norm(np.stack([raw_feature(e[s]['rows'][0])for s in A]).mean(0))
    out=dict(status='in_progress',actual=[actual(p)for p in paths],synthetic=[])
    def save():
        t=dest.with_suffix('.tmp');t.write_text(json.dumps(out,indent=2));t.replace(dest)
    save()
    for seed in(10501,10503):
        for residual in(.1,.35,.8):
            for noise in(.05,.15):out['synthetic'].append(synthetic(seed,residual,noise,mean));save()
    out['status']='complete';save()
