"""Wave 02: stable anchor plus learned contextual chart transport.
Context is inferred from raw query; supplied context is oracle only.
All chart targets use training identity pairs; no test identity labels enter.
Matched two-shot training-entity calibration; query unknown remains separate.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from pair_geometry import make, axes, ridge, score

def fit_reg(x,t,reg):
    z=np.column_stack([x,np.ones(len(x))])
    cov=z.T@z+reg*np.eye(z.shape[1])
    return np.linalg.solve(cov,z.T@t)

def fit_models(x,i,j,tr,k=12):
    mu=x[tr].mean(0)
    x=x-mu
    g=axes(x[tr],i[tr],k)
    base=x@g
    cls=np.arange(8)
    ctxw=ridge(x[tr],j[tr],cls,reg=.3)
    pred=np.argmax(np.column_stack([x,np.ones(len(x))])@ctxw,axis=1)
    # Learned stable anchor: average over observed training contexts.
    # Since query identity unknown, targets only used for chart training.
    anchors=np.stack([base[tr&(i==a)].mean(0) for a in range(64)])
    # Alternate reference: high-dimensional train context-normalized average.
    means=np.stack([x[tr&(j==q)].mean(0) for q in cls])
    norm=x-means[pred]
    norm_train=x[tr]-means[j[tr]]
    # supervised identity-invariant signal from same train data, additional context center control.
    p2=axes(norm_train,i[tr],k)
    meanbase=norm@p2
    reg=2.
    charts=np.stack([fit_reg(x[tr&(j==q)],anchors[i[tr&(j==q)]],reg) for q in cls])
    z=np.column_stack([x,np.ones(len(x))])
    mapped=np.einsum('nd,ndk->nk',z,charts[pred])
    oracle=np.einsum('nd,ndk->nk',z,charts[j])
    shuffled=np.einsum('nd,ndk->nk',z,charts[(pred+1)%8])
    # dense shared nonlinear-ish second-order features with same chart parameter budget:
    # add context-gated centered features as shared interaction ridge baseline.
    # Fitting one context-conditioned linear ridge is algebraically same chart except
    # shared intercept; separate pooled anchor ridge is distinct.
    pooled=z@fit_reg(x[tr],anchors[i[tr]],reg)
    return {'paired':base,'context_centered':meanbase,'chart':mapped,
            'chart_oracle':oracle,'chart_wrong_route':shuffled,'pooled':pooled},pred

def eval_model(z,i,j,r,tr,known,support,fresh,unknown):
    z=z/max(np.sqrt(np.mean(np.sum(z[tr]**2,axis=1))),1e-12)
    p,d,m=score(z[known],z[tr],i[tr],np.arange(64))
    n,dn,mn=score(z[fresh],z[support],i[support],np.arange(64,80))
    # matched 2-shot support, different observed contexts for calibration on train only
    # each training identity uses first observed context; queries from all other *train* contexts.
    minctx=np.array([j[tr&(i==a)].min() for a in range(64)])
    csel=np.zeros(len(i),bool);cqry=csel.copy()
    csel[tr]=(j[tr]==minctx[i[tr]])&(r[tr]<2)
    cqry[tr]=(j[tr]!=minctx[i[tr]])
    _,cd,_=score(z[cqry],z[csel],i[csel],np.arange(64))
    threshold=float(np.quantile(cd,.95))
    _,du,_=score(z[unknown],z[support],i[support],np.arange(64,80))
    return dict(known=float(np.mean(p==i[known])),fresh=float(np.mean(n==i[fresh])),
                accepted_correct=float(np.mean((n==i[fresh])&(dn<=threshold))),
                known_accept=float(np.mean(dn<=threshold)),
                unknown_accept=float(np.mean(du<=threshold)),
                auroc=float((du[:,None]>dn).mean()+.5*(du[:,None]==dn).mean()),
                min_margin=float(np.min(mn)),threshold=threshold)

def run(seed,mode):
    x,i,j,r=make(seed,mode)
    hide=((j-i)%8<2)
    tr=(i<64)&~hide; known=(i<64)&hide
    support=(i>=64)&(i<80)&(j==i%8)&(r<2)
    fresh=(i>=64)&(i<80)&(j!=i%8);unknown=i>=80
    models,pred=fit_models(x,i,j,tr)
    return {'context_route_known':float(np.mean(pred[known]==j[known])),
            'context_route_fresh':float(np.mean(pred[fresh]==j[fresh])),
            'models':{n:eval_model(z,i,j,r,tr,known,support,fresh,unknown) for n,z in models.items()}}
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=[2099,2111,2129,2153,2179])
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    res={m:{str(s):run(s,m) for s in a.seeds} for m in ['additive','overlap','nonlinear']}
    a.output.write_text(json.dumps(res,indent=2))
    for mode,c in res.items():
        print(mode,'route',np.mean([v['context_route_fresh'] for v in c.values()]))
        for model in next(iter(c.values()))['models']:
            print(model,{k:round(float(np.mean([v['models'][model][k] for v in c.values()])),4) for k in ['known','fresh','accepted_correct','known_accept','unknown_accept','auroc']})
if __name__=='__main__':main()
