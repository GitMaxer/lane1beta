"""Wave 03: consensus local geometry, truly held-out calibration identities.
Scores inference from raw sensory vectors only. Labels for known training
identities used to assemble correspondences (same supervision as ridge).
No class labels or context route are supplied at inference. The 16 calibration
identities are excluded from ALL model fitting and tune only rejection thresholds.
"""
import argparse,json
from pathlib import Path
import numpy as np
from pair_geometry import make, axes, ridge, score
from chart_geometry import fit_reg

N=48
C=8
def spectral_consensus(x,i,j,tr,k=12):
    """Classical MDS of pair distances averaged across co-observed contexts."""
    sums=np.zeros((N,N)); counts=np.zeros((N,N))
    for c in range(C):
        ids=np.unique(i[tr&(j==c)])
        centers=np.array([x[tr&(j==c)&(i==p)].mean(0) for p in ids])
        d=((centers[:,None]-centers[None,:])**2).sum(-1)
        ix=np.ix_(ids,ids)
        sums[ix]+=d/max(np.median(d[d>0]),1e-12)
        counts[ix]+=1
    assert np.min(counts)>0
    d=sums/counts
    h=np.eye(N)-np.ones((N,N))/N
    e,v=np.linalg.eigh(-.5*h@d@h)
    return v[:,-k:]*np.sqrt(np.maximum(e[-k:],0))

def models(x,i,j,tr,k=12,reg=2.):
    x=x-x[tr].mean(0)
    z=np.column_stack([x,np.ones(len(x))])
    ctxw=ridge(x[tr],j[tr],np.arange(C),reg=.3)
    pred=np.argmax(z@ctxw,axis=1)
    base=x@axes(x[tr],i[tr],k)
    means=np.stack([x[tr&(j==q)].mean(0) for q in range(C)])
    norm=x-means[pred]
    p2=axes(x[tr]-means[j[tr]],i[tr],k)
    ag=np.stack([base[tr&(i==a)].mean(0) for a in range(N)])
    sc=spectral_consensus(x,i,j,tr,k)
    out={'paired':base,'context_centered':norm@p2}
    for name,targets in [('pair_chart',ag),('consensus_chart',sc),('onehot_chart',np.eye(N))]:
        maps=np.stack([fit_reg(x[tr&(j==q)],targets[i[tr&(j==q)]],reg) for q in range(C)])
        out[name]=np.einsum('nd,ndk->nk',z,maps[pred])
        out[name+'_wrong']=np.einsum('nd,ndk->nk',z,maps[(pred+1)%C])
        out[name+'_pooled']=z@fit_reg(x[tr],targets[i[tr]],reg)
    return out, pred

def summarize(z,tr,cal_s,cal_q,support,fresh,unknown,i):
    norm=max(np.sqrt(np.mean(np.sum(z[tr]**2,axis=1))),1e-12)
    z=z/norm
    pc,dc,mc=score(z[cal_q],z[cal_s],i[cal_s],np.arange(48,64))
    # Fixed quantile on *unseen* calibration identities, no test-set threshold.
    threshold=float(np.quantile(dc,.90))
    p,d,m=score(z[fresh],z[support],i[support],np.arange(64,80))
    _,du,_=score(z[unknown],z[support],i[support],np.arange(64,80))
    return dict(cal_accuracy=float(np.mean(pc==i[cal_q])),
                fresh_accuracy=float(np.mean(p==i[fresh])),
                correct_accepted=float(np.mean((p==i[fresh])&(d<=threshold))),
                known_accepted=float(np.mean(d<=threshold)),
                unknown_accepted=float(np.mean(du<=threshold)),
                unknown_auroc=float((du[:,None]>d).mean()+.5*(du[:,None]==d).mean()),
                dim=z.shape[1],threshold=threshold)
def run(seed,mode):
    x,i,j,r=make(seed,mode)
    tr=(i<N)&((j-i)%C>=2)
    cal=(i>=48)&(i<64)
    test=(i>=64)&(i<80)
    support=(j==i%C)&(r<2)
    query=j!=i%C
    unknown=i>=80
    assert not np.any(tr&(cal|test|unknown))
    z,pred=models(x,i,j,tr)
    return {'context_route':float(np.mean(pred[test&query]==j[test&query])),
            'models':{name:summarize(a,tr,cal&support,cal&query,test&support,test&query,unknown,i) for name,a in z.items()}}
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=[2203,2213,2237,2267,2281])
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    res={m:{str(s):run(s,m) for s in a.seeds} for m in ['additive','overlap','nonlinear']}
    a.output.write_text(json.dumps(res,indent=2))
    for mode,c in res.items():
        print(mode,'route',np.mean([v['context_route'] for v in c.values()]))
        for model in next(iter(c.values()))['models']:
            print(model,{k:round(float(np.mean([v['models'][model][k] for v in c.values()])),4) for k in ['fresh_accuracy','correct_accepted','known_accepted','unknown_accepted','unknown_auroc']})
if __name__=='__main__':main()
