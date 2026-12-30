"""Wave 01: paired-coordinate identification. Synthetic, no native claim.

Learns identity-stable and context-stable coordinates from *training* group
pairs. No query labels or group membership passed to encoder or decoder.
An additive latent world is positive control; overlapping nonlinear worlds
and shuffled pairing challenge identifiability. Geometry is frozen for all
few-shot novel entities. All baselines get the same support and labels.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np

def rng(seed):
    return np.random.default_rng(seed)

def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True),1e-12)

def group_cov(x, y):
    residual=x.copy()
    for c in np.unique(y):
        m=y==c
        residual[m]-=x[m].mean(0)
    return residual.T@residual/len(x)

def axes(x, groups, k, reg=.03):
    """Generalized eigenspace: maximize total variance vs within-pair variance."""
    z=x-x.mean(0)
    c=z.T@z/len(z)
    w=group_cov(x,groups)
    e,v=np.linalg.eigh(w+reg*np.trace(c)/len(c)*np.eye(len(c)))
    inv=(v/np.sqrt(np.maximum(e,1e-12)))@v.T
    f,u=np.linalg.eigh(inv@c@inv)
    return inv@u[:,np.argsort(f)[-k:][::-1]]

def pca(x,k):
    z=x-x.mean(0)
    return np.linalg.svd(z,full_matrices=False)[2][:k].T

def ridge(x,y,classes,reg=.1):
    z=np.column_stack([x,np.ones(len(x))])
    t=(y[:,None]==classes).astype(float)
    return np.linalg.solve(z.T@z+reg*np.eye(z.shape[1]),z.T@t)

def classification(x,labels,classes):
    return x@np.array([x[labels==c].mean(0) for c in classes]).T

def score(z, support, support_y, classes):
    centers=np.array([support[support_y==c].mean(0) for c in classes])
    d=((z[:,None,:]-centers[None,:,:])**2).sum(-1)
    order=np.argsort(d,axis=1)
    return classes[order[:,0]],d[np.arange(len(d)),order[:,0]],d[np.arange(len(d)),order[:,1]]-d[np.arange(len(d)),order[:,0]]

def make(seed, mode, d=64, n=96, c=8, k=12, nrep=3):
    g=rng(seed)
    ident=normalize(g.normal(size=(n,k)))*np.sqrt(k)
    ctx=normalize(g.normal(size=(c,k)))*np.sqrt(k)
    # Mixing is not orthogonal, but disjoint factors are identifiable in additive control.
    a=normalize(g.normal(size=(k,d)))
    b=normalize(g.normal(size=(k,d)))
    if mode=='overlap': b=.75*a+.25*b
    x=[]; i=[]; j=[]; rep=[]
    for p in range(n):
        for q in range(c):
            for r in range(nrep):
                z=ident[p]@a+2.5*ctx[q]@b
                if mode=='nonlinear':
                    z+=1.75*(ident[p]*ctx[q])@a
                    z=np.tanh(z)
                z+=.20*g.normal(size=d)
                x.append(z);i.append(p);j.append(q);rep.append(r)
    return map(np.asarray,(x,i,j,rep))

def fit_predict(seed, mode, k=12):
    x,i,j,r=make(seed,mode,k=k)
    # Training entities 0..63, 2 hidden contexts per entity, distinct heldout replicate.
    hide=((j-i)%8<2)
    tr=(i<64)&~hide
    # Freeze all geometry before support or queries from novel entities.
    known=(i<64)&hide
    # Novel support: identities 64..79 observed only in one context, 2 repeats.
    support=(i>=64)&(i<80)&(j==i%8)&(r<2)
    fresh=(i>=64)&(i<80)&(j!=i%8)
    unknown=i>=80
    assert not np.any(tr&(known|support|fresh|unknown))
    mu=x[tr].mean(0)
    x=x-mu
    g=rng(seed+100000)
    def shuffled(y):
        return g.permutation(y)
    transforms={
        'raw':np.eye(x.shape[1]),
        'pca':pca(x[tr],k),
        'random':np.linalg.qr(g.normal(size=(x.shape[1],k)))[0],
        'pair_identity':axes(x[tr],i[tr],k),
        'pair_context':axes(x[tr],j[tr],k),
        'pair_shuffled':axes(x[tr],shuffled(i[tr]),k),
    }
    out={}
    for name,p in transforms.items():
        z=x@p
        # All models normalized by global training scale only, no query fit.
        z/=max(np.sqrt(np.mean(np.sum(z[tr]**2,axis=1))),1e-12)
        pid,dist,margin=score(z[known],z[tr],i[tr],np.arange(64))
        cid,_,_=score(z[known],z[tr],j[tr],np.arange(8))
        new,dnew,mnew=score(z[fresh],z[support],i[support],np.arange(64,80))
        # Calibrate unknown threshold solely with leave-one-identity-out train support:
        # known validation calibration is held out from prototype fitting at replicate 2.
        calfit=tr&(r<2); calval=tr&(r==2)
        _,cd,_=score(z[calval],z[calfit],i[calfit],np.arange(64))
        thr=float(np.quantile(cd,.95))
        un,du,mu_=score(z[unknown],z[support],i[support],np.arange(64,80))
        # Also report raw AUROC (not threshold chosen on unknown).
        auroc=float((du[:,None]>dnew).mean()+.5*(du[:,None]==dnew).mean())
        out[name]={'known_identity':float(np.mean(pid==i[known])),
                  'known_context':float(np.mean(cid==j[known])),
                  'novel_identity':float(np.mean(new==i[fresh])),
                  'novel_known_acceptance':float(np.mean(dnew<=thr)),
                  'unknown_false_accept':float(np.mean(du<=thr)),
                  'unknown_auroc':auroc,
                  'known_median_margin':float(np.median(margin)),
                  'projector_bytes':int(p.nbytes),
                  'support_bytes':int(16*z.shape[1]*z.dtype.itemsize),
                  'dimension':int(z.shape[1])}
    # Supervised dense linear on same training samples; no zero-shot new class readout,
    # use training classifier logits as embedding for the identical support-based retrieval.
    for tag,y,classes in [('ridge_identity',i,np.arange(64)),('ridge_context',j,np.arange(8))]:
        w=ridge(x[tr],y[tr],classes)
        z=np.column_stack([x,np.ones(len(x))])@w
        z/=max(np.sqrt(np.mean(np.sum(z[tr]**2,axis=1))),1e-12)
        pid,d,m=score(z[known],z[tr],i[tr],np.arange(64))
        cid,_,_=score(z[known],z[tr],j[tr],np.arange(8))
        ni,dn,mn=score(z[fresh],z[support],i[support],np.arange(64,80))
        _,cd,_=score(z[tr&(r==2)],z[tr&(r<2)],i[tr&(r<2)],np.arange(64))
        thr=float(np.quantile(cd,.95))
        _,du,_=score(z[unknown],z[support],i[support],np.arange(64,80))
        out[tag]={'known_identity':float(np.mean(pid==i[known])),
                  'known_context':float(np.mean(cid==j[known])),
                  'novel_identity':float(np.mean(ni==i[fresh])),
                  'novel_known_acceptance':float(np.mean(dn<=thr)),
                  'unknown_false_accept':float(np.mean(du<=thr)),
                  'unknown_auroc':float((du[:,None]>dn).mean()+.5*(du[:,None]==dn).mean()),
                  'known_median_margin':float(np.median(m)),
                  'projector_bytes':int(w.nbytes),'support_bytes':int(16*z.shape[1]*8),'dimension':int(z.shape[1])}
    return {'train':int(tr.sum()),'known':int(known.sum()),'support':int(support.sum()),'novel':int(fresh.sum()),'unknown':int(unknown.sum()),'models':out}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[2027,2039,2053,2069,2081])
    a=p.parse_args()
    start=time.monotonic()
    res={m:{str(s):fit_predict(s,m) for s in a.seeds} for m in ['additive','overlap','nonlinear']}
    a.output.write_text(json.dumps({'seeds':a.seeds,'worlds':res,'wall_s':time.monotonic()-start},indent=2))
    for mode,c in res.items():
        print(mode)
        for model in next(iter(c.values()))['models']:
            print(model, {k:round(float(np.mean([v['models'][model][k] for v in c.values()])),4) for k in ['known_identity','known_context','novel_identity','novel_known_acceptance','unknown_false_accept','unknown_auroc']})
if __name__=='__main__':main()
