"""M145 participant-level rank-calibrated paired witness risk.
FIT/selection, CAL rank, and HELD participants disjoint. Within-person
all unequal activity-record pairs are declared negatives; activity code
only identifies separate recordings for the negative audit, never model
input. Cross-person negatives are an extra empirical stress, no bound.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .paired_physical_embedding import fit_embedding,choose_clusters,nearest,mismatch
from .physical_domain_inventory import build_geometry
from .participant_pair_risk import threshold

def run(seed,cache,users):
    rng=np.random.default_rng(seed);u=list(map(int,rng.permutation(users)));parts={'fit':u[:16],'sel':u[16:23],'cal':u[23:35],'held':u[35:]}
    def pack(part):
        rows=[(p,a) for p in parts[part] for a in PHRASES];x,y=(np.stack([cache[p,a]['signature'][w] for p,a in rows]) for w in (0,1));return x,y,np.asarray([str(p) for p,a in rows]),[f'{p}:{a}:pair' for p,a in rows]
    x,y,gf,fs=pack('fit');a,b,gs,ss=pack('sel');c,d,gc,cs=pack('cal');h,j,gh,hs=pack('held')
    model=fit_embedding(x,y,gf,'pair',seed=seed);_,dim,k,centers,_,_=choose_clusters(model,x,y,a,b,gs,seed)
    geom=build_geometry(WISDM_SHA,fs,gf,model,dim,centers,zip(ss,gs,a,b));scale=np.asarray(model.scale)
    def data(x,y):
        X=model.transform(x,dim);Y=model.transform(y,dim)
        def classify(Z):
            distances=np.sum((Z[:,None,:]-centers[None,:,:])**2,axis=2);order=np.argsort(distances,axis=1);ix=order[:,0];lo=distances[np.arange(len(Z)),ix];hi=distances[np.arange(len(Z)),order[:,1]];return ix,lo,(hi-lo)/np.maximum(hi,1e-12)
        return X,Y,classify(X),classify(Y)
    X,Y,(ix,*_),(iy,*_)=data(x,y);scales={}
    for z in range(k):
        q=(ix==z)&(iy==z)
        if q.sum()>=3:scales[z]=(np.maximum(np.median(abs(X[q]-Y[q]),axis=0),.05),np.maximum(np.median(abs((x[q]-y[q])/scale),axis=0),.05))
    def scores(x,y,g):
        X,Y,(ix,dx,mx),(iy,dy,my)=data(x,y);z=np.full((len(x),len(y)), -1,int);s=np.full((3,len(x),len(y)),np.inf)
        for domain,lim in enumerate(geom.limits):
            if lim is None or domain not in scales:continue
            u=np.where((ix==domain)&(dx<=lim[0])&(mx>=lim[1]))[0];v=np.where((iy==domain)&(dy<=lim[0])&(my>=lim[1]))[0]
            if not len(u) or not len(v):continue
            rz,rr=scales[domain];sl=np.mean(((X[u,None,:]-Y[None,v,:])/rz)**2,axis=2);sr=np.mean((((x[u,None,:]-y[None,v,:])/scale)/rr)**2,axis=2)
            z[np.ix_(u,v)]=domain
            for i,val in enumerate((sl,sr,np.maximum(sl,sr))):s[i][np.ix_(u,v)]=val
        same=g[:,None]==g[None,:];pos=np.eye(len(x),dtype=bool);neg=same&~pos
        return s,z,pos,neg
    ss,zs,ps,ns=scores(a,b,gs);sc,zc,pc,nc=scores(c,d,gc);sh,zh,ph,nh=scores(h,j,gh)
    policy={}
    for domain in range(k):
        options=[]
        for m in range(3):
            pos=ss[m][ps&(zs==domain)];neg=ss[m][ns&(zs==domain)]
            if len(pos)<2:continue
            qp=max(float(np.quantile(pos,.90)),1e-12)
            qn=float(np.min(neg)) if len(neg) else np.inf;t=min(qp,float(np.nextafter(qn,-np.inf)))
            n=int((pos<=t).sum())
            # Selection ONLY: threshold chosen from selection set; normalized
            # score fixed before independent rank-calibration participants.
            if n>=2 and t>0:options.append((n,-m,t,m))
        if options:
            _,_,t,m=max(options);policy[domain]=(m,t)
    def compose(s,z):
        out=np.full(z.shape,np.inf)
        for dom,(m,t) in policy.items():q=z==dom;out[q]=s[m][q]/t
        return out
    a0=compose(sc,zc);b0=compose(sh,zh);mins=[]
    for person in sorted(set(gc)):
        q=nc&(gc[:,None]==person);mins.append(float(np.min(a0[q])))
    def audit(t):
        # inf denotes noncandidate, never admit even with inf threshold.
        accept=np.isfinite(b0)&(b0<=t);false=accept&nh
        groups=sum(bool(np.any(false&(gh[:,None]==person))) for person in set(gh));cross=(gh[:,None]!=gh[None,:])
        return dict(positive=int((accept&ph).sum()),within_negative=int(false.sum()),within_groups_with_error=int(groups),cross_negative=int((accept&cross).sum()))
    result={}
    for alpha in (.05,.10,.20,.30,.40):
        t,bound,rank=threshold(mins,alpha);result[str(alpha)]=dict(threshold=t if np.isfinite(t) else str(t),rank=rank,marginal_bound=bound,**audit(t))
    return dict(seed=seed,dim=dim,k=k,participants={p:len(v) for p,v in parts.items()},selected_domains=len(policy),cal_group_minima=[v if np.isfinite(v) else str(v) for v in mins],held_positive=int(ph.sum()),held_within_negative=int(nh.sum()),held_cross_negative=int((gh[:,None]!=gh[None,:]).sum()),baseline_geometry=dict(positive=int(((zh>=0)&ph).sum()),within_negative=int(((zh>=0)&nh).sum()),cross_negative=int(((zh>=0)&(gh[:,None]!=gh[None,:])).sum())),selection_only=audit(1.),rank_policies=result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=[]
    for seed in (145101,145111,145121,145131):
        z=run(seed,cache,users);out.append(z);print(z,flush=True)
        a.out.write_text(json.dumps(dict(scope='participant-marginal rank-calibrated within-participant mismatched-pair false-accept risk, cross-participant empirical only',sources=['https://doi.org/10.24432/C5HK59','https://arxiv.org/abs/2306.06342','https://arxiv.org/abs/2110.01052','https://arxiv.org/abs/2208.02814'],archive_sha=WISDM_SHA,panels=out,complete=len(out)==4),indent=2,sort_keys=True)+'\n')
