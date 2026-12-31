"""M142 independent physical pair-consistency gate.
Discovered geometry/thresholds selected on CAL1; independent CAL2
requires zero mismatched-source pairs before accepting a domain.
Actual source identity cannot be inferred solely from physical
similarity; mismatched-pair false accept measured on HELD.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .paired_physical_embedding import fit_embedding,choose_clusters,nearest,mismatch
from .physical_domain_inventory import build_geometry

def run(seed,cache,users):
    rng=np.random.default_rng(seed);u=list(map(int,rng.permutation(users)));parts={'fit':u[:16],'cal1':u[16:23],'cal2':u[23:30],'held':u[30:]}
    def pack(part):
        rows=[(p,a) for p in parts[part] for a in PHRASES];rng.shuffle(rows);x,y=(np.stack([cache[p,a]['signature'][w] for p,a in rows]) for w in (0,1));return x,y,np.asarray([str(p) for p,a in rows]),[f'{p}:{a}:pair' for p,a in rows]
    x,y,gf,fs=pack('fit');a,b,g1,s1=pack('cal1');c,d,g2,s2=pack('cal2');h,j,gh,sh=pack('held')
    model=fit_embedding(x,y,gf,'pair',seed=seed);_,dim,k,centers,_,_=choose_clusters(model,x,y,a,b,g1,seed)
    geom=build_geometry(WISDM_SHA,fs,gf,model,dim,centers,zip(s1,g1,a,b))
    # Robust within-domain FIT difference scales; no class labels.
    l=nearest(model.transform(x,dim),centers);r=nearest(model.transform(y,dim),centers)
    zdelta=model.transform(x,dim)-model.transform(y,dim);raw=(x-y)/np.asarray(model.scale)
    scales={}
    for domain in range(k):
        q=(l==domain)&(r==domain)
        if int(q.sum())<3:continue
        z=np.maximum(np.median(abs(zdelta[q]),axis=0),.05);v=np.maximum(np.median(abs(raw[q]),axis=0),.05)
        scales[domain]=(z,v)
    def score(x0,y0,domain,mode):
        if domain not in scales:return float('inf')
        dz=(model.transform(np.asarray([x0]),dim)-model.transform(np.asarray([y0]),dim))[0];dr=(x0-y0)/np.asarray(model.scale);z,r=scales[domain]
        a=float(np.mean((dz/z)**2));b=float(np.mean((dr/r)**2))
        return a if mode=='latent' else b if mode=='raw' else max(a,b)
    def sample(x0,y0,groups,offset):
        pos=[(a,b,geom.match(a,b)) for a,b in zip(x0,y0)]
        neg=[]
        for i in range(4):
            p=mismatch(groups,seed+offset+i);neg += [(a,y0[j],geom.match(a,y0[j])) for a,j in zip(x0,p)]
        return pos,neg
    p1,n1=sample(a,b,g1,100);p2,n2=sample(c,d,g2,200);ph,nh=sample(h,j,gh,300)
    best={};cal={}
    for domain in range(k):
        options=[]
        for mode in ('latent','raw','both'):
            pos=[score(x,y,domain,mode) for x,y,z in p1 if z==domain];neg=[score(x,y,domain,mode) for x,y,z in n1 if z==domain]
            if not pos:continue
            if domain not in scales:continue
            threshold=float(min(np.quantile(pos,.95),np.nextafter(min(neg),-np.inf))) if neg else float(np.quantile(pos,.95))
            good=sum(v<=threshold for v in pos)
            if good>=2:options.append((good,-threshold,mode,threshold))
        if not options:continue
        good,_,mode,th=max(options)
        valgood=sum(z==domain and score(x,y,domain,mode)<=th for x,y,z in p2);valbad=sum(z==domain and score(x,y,domain,mode)<=th for x,y,z in n2)
        cal[str(domain)]=dict(mode=mode,threshold=th,fit_cal1_good=good,cal2_good=valgood,cal2_bad=valbad,admitted=valgood>=2 and valbad==0)
        if valgood>=2 and valbad==0:best[domain]=(mode,th)
    def passing(row):
        x,y,z=row
        if z not in best:return False
        mode,th=best[z];return score(x,y,z,mode)<=th
    return dict(seed=seed,k=k,dim=dim,participants={p:len(v) for p,v in parts.items()},cal_domains=len(cal),confirmed_domains=len(best),held_positive=len(ph),held_negative=len(nh),baseline_positive=sum(z is not None for x,y,z in ph),baseline_negative=sum(z is not None for x,y,z in nh),strict_positive=sum(passing(q) for q in ph),strict_negative=sum(passing(q) for q in nh),cal2_strict_bad=sum(passing(q) for q in n2),domains=cal)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=[]
    for seed in (142101,142111,142121,142131):
        z=run(seed,cache,users);out.append(z);print(z,flush=True)
        a.out.write_text(json.dumps(dict(scope='independent CAL pair consistency and held mismatched source qualification, no action input to embedding',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,panels=out,complete=len(out)==4),indent=2,sort_keys=True)+'\n')
