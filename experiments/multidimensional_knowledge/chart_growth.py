"""Wave 04: append-only new contextual charts with frozen identity anchors.

Novel context 7 is absent from base fit. A fixed subset of known training
identities provides 4/8/16/32 new context correspondences, never novel or
calibration identities. Existing charts and identity anchor bytes immutable.
Route inference uses observed raw sensor vector and context means only; oracle
route is explicit diagnostic. Measure old-context stability vs new route.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from pair_geometry import make, axes, score
from chart_geometry import fit_reg

N=48
C=7
def mean_digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def mds_missing(x,i,j,tr,k=12):
    sums=np.zeros((N,N)); counts=np.zeros((N,N))
    for c in range(C):
        ids=np.unique(i[tr&(j==c)])
        centers=np.array([x[tr&(j==c)&(i==p)].mean(0) for p in ids])
        d=((centers[:,None]-centers[None,:])**2).sum(-1)
        ix=np.ix_(ids,ids)
        sums[ix]+=d/max(np.median(d[d>0]),1e-12);counts[ix]+=1
    assert np.min(counts)>0
    d=sums/counts
    h=np.eye(N)-np.ones((N,N))/N
    e,v=np.linalg.eigh(-.5*h@d@h)
    return v[:,-k:]*np.sqrt(np.maximum(e[-k:],0))

def route(x, means):
    return np.argmin(((x[:,None]-means[None,:])**2).sum(-1),axis=1)

def run(seed,mode):
    x,i,j,r=make(seed,mode)
    tr=(i<N)&(j<C)&((j-i)%8>=2)
    x=x-x[tr].mean(0)
    z=np.column_stack([x,np.ones(len(x))])
    anchor=mds_missing(x,i,j,tr)
    means=np.stack([x[tr&(j==c)].mean(0) for c in range(C)])
    maps=np.stack([fit_reg(x[tr&(j==c)],anchor[i[tr&(j==c)]],2.) for c in range(C)])
    old_route=route(x,means)
    old_coords=np.einsum('nd,ndk->nk',z,maps[old_route])
    hash0=mean_digest(anchor);hmap=mean_digest(maps)
    old=(i>=64)&(i<80)&(j<C)
    test=(i>=64)&(i<80)&(j==7)
    support=(i>=64)&(i<80)&(j==i%C)&(r<2)
    unk=(i>=80)&(j==7)
    calS=(i>=48)&(i<64)&(j==i%C)&(r<2)
    calQ=(i>=48)&(i<64)&(j==7)
    assert not np.any((tr|support|calS|calQ)&test)
    res={}
    rng=np.random.default_rng(seed+10000)
    order=rng.permutation(N)
    for n in [0,4,8,16,32,48]:
        if n>0:
            s=(j==7)&np.isin(i,order[:n])&(r<2)
            assert not np.any(s&(test|unk|calS|calQ|support))
            extra=fit_reg(x[s],anchor[i[s]],2.)
            m2=np.concatenate([maps,extra[None]],0)
            mean2=np.concatenate([means,x[s].mean(0)[None]],0)
        else:
            m2,mean2=maps,means
        assert mean_digest(anchor)==hash0 and mean_digest(m2[:C])==hmap
        pr=route(x,mean2)
        coords=np.einsum('nd,ndk->nk',z,m2[pr])
        # Counterfactual evaluation on the fixed existing route: exactly same coordinates.
        frozen_path=np.einsum('nd,ndk->nk',z,m2[old_route])
        assert mean_digest(frozen_path)==mean_digest(old_coords)
        p,d,_=score(coords[test],coords[support],i[support],np.arange(64,80))
        _,dc,_=score(coords[calQ],coords[calS],i[calS],np.arange(48,64))
        _,du,_=score(coords[unk],coords[support],i[support],np.arange(64,80))
        t=float(np.quantile(dc,.90))
        po,*_=score(coords[old],coords[support],i[support],np.arange(64,80))
        row={'new_context_route':float(np.mean(pr[test]==7)),
             'old_context_route':float(np.mean(pr[old]==j[old])),
             'old_route_changed':float(np.mean(pr[old]!=old_route[old])),
             'old_identity_top1':float(np.mean(po==i[old])),
             'new_identity_top1':float(np.mean(p==i[test])),
             'new_correct_accepted':float(np.mean((p==i[test])&(d<=t))),
             'unknown_false_accept':float(np.mean(du<=t)),
             'unknown_auc':float((du[:,None]>d).mean()+.5*(du[:,None]==d).mean()),
             'existing_anchor_bytes_exact':True,'existing_chart_bytes_exact':True}
        if n:
            zo=z[test]@extra
            v,_,_=score(zo,coords[support],i[support],np.arange(64,80))
            row['oracle_new_route_top1']=float(np.mean(v==i[test]))
        res[str(n)]=row
    return res

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=[2293,2309,2333,2347,2371])
    p.add_argument('--output',type=Path,required=True)
    opt=p.parse_args()
    res={m:{str(s):run(s,m) for s in opt.seeds} for m in ['additive','overlap','nonlinear']}
    opt.output.write_text(json.dumps(res,indent=2))
    for mode,c in res.items():
        print(mode)
        for n in ['0','4','8','16','32','48']:
            print(n,{k:round(float(np.mean([v[n][k] for v in c.values()])),4) for k in ['new_context_route','old_route_changed','old_identity_top1','new_identity_top1','new_correct_accepted','unknown_false_accept']})
if __name__=='__main__':main()
