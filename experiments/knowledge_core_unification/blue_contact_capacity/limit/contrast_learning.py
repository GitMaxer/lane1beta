"""Detached local contact orientation learned from paired observed changes.
No class labels in fitting W; pair correspondence from observed source.
Actual fixed native mask and balanced projector; native tree probe, not Flat.
All W candidates rotate by same angle and preserve original row norm.
"""
from pathlib import Path
import argparse,copy,json,numpy as np,torch
from limit import make,B,D
try:
    from experiments.knowledge_core_unification.adaptive_geometric_neurodynamics.contact_transport import ContactProjector
except ModuleNotFoundError:  # standalone exact-source development checkout
    from blue_contact_upstream.contact_transport import ContactProjector
ANGLE=.35

def fit_directions(X,pairs,w,seed):
    # X is [observations,m] and pairs index two exposures where a typed
    # relation changed, order is randomized. Fit never sees class labels.
    a,b=X[pairs[:,0]],X[pairs[:,1]];d=a-b;m=(a+b)*.5
    c=d.T@d/len(d);n=m.T@m/len(m)+.05*np.eye(len(w));v=X.T@X/len(X)
    rng=np.random.default_rng(seed);perm=rng.permutation(len(b));s=a-b[perm];cs=s.T@s/len(s)
    u=w/np.linalg.norm(w)
    def grad(c,n):
        y=c@u;z=n@u;return y/(u@z)-z*(u@y)/(u@z)**2
    raw={'structural':grad(c,n),'analog':v@u,'shuffled':grad(cs,n),'random':rng.normal(size=len(u))}
    out={'stock':w.copy()}
    for key,g in raw.items():
        h=g-u*(u@g);norm=np.linalg.norm(h)
        if norm<1e-10:raise RuntimeError('undefined tangent control')
        out[key]=np.linalg.norm(w)*(np.cos(ANGLE)*u+np.sin(ANGLE)*h/norm)
    return out

def metrics(X,y,pair,w,fitX,fitY):
    u=w/np.linalg.norm(w);v=X@u;f=fitX@u;mu=np.array([f[fitY==k].mean() for k in (0,1)]);pred=np.argmin((v[:,None]-mu[None,:])**2,axis=1);d=v[pair[:,1]]-v[pair[:,0]]
    z=X-v[:,None]*u;nmse=float(np.sum(z*z)/np.sum(X*X));return dict(correct=int((pred==y).sum()),n=len(y),pair_both=int(np.all((pred==y).reshape(-1,2),axis=1).sum()),pairs=len(pair),same_context_margin=float(np.mean(abs(d))),analog_nmse=nmse)

def data(rng,projector,b,signal,nuisance,ctx):
    # A finite typed fact changes along signal, with stronger independent
    # nuisance/context directions. Each split uses fresh context draws.
    x=[];y=[];rows=[]
    for i in range(ctx):
        mix=rng.normal(size=len(nuisance));mid=mix@nuisance*1.2
        for label in (0,1):
            h=np.zeros((B,D),np.float32);h[b]=mid+(2*label-1)*.35*signal+rng.normal(scale=.02,size=D);f=projector.project(h);x.append(f.values.copy());y.append(label)
        rows.append((2*i,2*i+1))
    return np.array(x),np.array(y),np.array(rows)

@torch.no_grad()
def native(tree,b,x,y,w0,mode):
    # One physical DendriticTree call per independent batch sample, reset
    # actual tissue state, only the experimental local row is changed.
    t=copy.deepcopy(tree);ids=np.flatnonzero(tree.mask.numpy()==b);t.w_syn[b,ids]=torch.from_numpy(w0.astype(np.float32));z=torch.zeros((len(x),tree.n));a=torch.from_numpy(x.copy());out=t.step(a,z,apical_potential=z-70.)
    raw=a@t.w_syn.T;v=t.branch_v[:,0,b].detach().numpy();m=v[1::2]-v[::2];d=out[1::2]-out[::2];return dict(samples=len(x),raw_pair_distinct=int(((raw[1::2,b]-raw[::2,b]).abs()>1e-7).sum()),branch_pairs_distinct=int((abs(m)>1e-7).sum()),drive_pair_distinct=int((d.norm(dim=1)>1e-7).sum()),branch_mean_abs_gap=float(np.mean(abs(m))),drive_mean_l2=float(d.norm(dim=1).mean()),plateaus=int(t._last_on.sum()))

def run(seeds):
    out=[]
    for seed in seeds:
        tree,mask=make(seed);p=ContactProjector(mask,seed+7);rng=np.random.default_rng(seed+11)
        for b,ids0 in enumerate(p.indices):
            ids=np.array(ids0,copy=True)
            basis=np.linalg.qr(rng.normal(size=(D,4)))[0].T;signal,nuisance=basis[0],basis[1:];fit,y,pair=data(rng,p,b,signal,nuisance,80);cal,cy,cp=data(rng,p,b,signal,nuisance,32);held,hy,hp=data(rng,p,b,signal,nuisance,80)
            # Randomize training pair direction; training ignores y. Calibration
            # is measured only, not used to tune ANGLE or any arm.
            q=pair.copy();flip=rng.random(len(q))<.5;q[flip]=q[flip,::-1];w=tree.w_syn[b,ids].numpy().astype(np.float64);ws=fit_directions(fit[:,ids].astype(np.float64),q,w,seed+b);rows={}
            for k,v in ws.items():
                rows[k]=dict(delta=float(np.linalg.norm(v-w)),norm=float(np.linalg.norm(v)),cal=metrics(cal[:,ids],cy,cp,v,fit[:,ids],y),held=metrics(held[:,ids],hy,hp,v,fit[:,ids],y),actual_tree=native(tree,b,held,hy,v,k))
            out.append(dict(seed=seed,branch=b,contacts=len(ids),arms=rows))
    return dict(records=out,angle=ANGLE,scope='synthetic controlled relation factor with source-paired observations; labels only evaluation centroids; actual isolated DendriticTree probes but no Flat, no learner labels/inference targets or language; local branch row experimental not production AGD')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[15961,15967,15971,15973,15979,15991,15997,16001]);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);a.output.write_text(json.dumps(run(a.seeds),indent=2,allow_nan=False))
