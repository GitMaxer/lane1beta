"""M136 directed physical transition discovery by reversal equivariance.
HAPT real before/after windows split in two actual halves. No action
labels in FIT/CAL or resolution selection. Physical reverse is a
mathematical reflection hypothesis, not a measured reversed action.
Audit actual reciprocal recordings and direction labels only HELD.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA,PHRASES
from .benchmark_sensor_state_geometry import feature
from .paired_physical_embedding import fit_embedding,choose_clusters,nearest,mutual_information,mismatch
from .reversal_physical_embedding import pair,reverse,fit_parity,choose_parity
from .latent_physical_domains import ari
INVERSE={7:8,8:7,9:10,10:9,11:12,12:11}

def run(seed,ev,users):
    rng=np.random.default_rng(seed);u=list(map(int,rng.permutation(users)));parts={'fit':u[:12],'cal':u[12:20],'held':u[20:]}
    def pack(part):
        rows=[(p,a) for p in parts[part] for a in PHRASES];rng.shuffle(rows);out=[]
        for start,end in ((0,32),(32,64)):
            data=[]
            for rr in rows:
                v=ev[rr];a=feature(v['before'][start:end],'gravity_dynamic');b=feature(v['after'][start:end],'gravity_dynamic');data.append(pair(a,b))
            out.append(np.stack(data))
        return rows,out[0],out[1],np.asarray([p for p,a in rows]),np.asarray([a for p,a in rows])
    f,x,y,gf,_=pack('fit');c,a,b,gc,_=pack('cal');h,u,v,gh,labels=pack('held');results={}
    for mode in ('delta','joint','parity','paired_parity'):
        if mode=='delta':
            nn=x.shape[1]//2;tr=lambda z:z[:,nn:];model=fit_embedding(tr(x),tr(y),gf,'pair',seed=seed);best=choose_clusters(model,tr(x),tr(y),tr(a),tr(b),gc,seed,dims=(4,8,12),ks=(2,3,4,6,8,10))
        elif mode=='joint':
            tr=lambda z:z;model=fit_embedding(x,y,gf,'pair',seed=seed);best=choose_clusters(model,x,y,a,b,gc,seed,dims=(4,8,12,16),ks=(2,3,4,6,8,10))
        else:
            tr=lambda z:z;model=fit_parity(x,y,gf,seed);best=choose_parity(model,x,y,a,b,gc,seed,paired=mode=='paired_parity')
        if best is None:results[mode]=dict(qualified=False);continue
        score,d,k,centers,mi,null=best;l=nearest(model.transform(tr(u),d),centers);r=nearest(model.transform(tr(v),d),centers);rev=nearest(model.transform(tr(reverse(u)),d),centers)
        index={p:i for i,p in enumerate(h)};actual=np.asarray([l[index[(p,INVERSE[code])]] for p,code in h]);hm=mutual_information(l,r,k);hn=float(np.mean([mutual_information(l,r[mismatch(gh,seed+i)],k) for i in range(4)]))
        results[mode]=dict(qualified=True,d=d,k=k,cal_excess_mi=mi-null,held_pair_ari=ari(l,r),held_pair_exact=float(np.mean(l==r)),held_direction_ari=float((ari(l,labels)+ari(r,labels))*.5),held_excess_mi=hm-hn,reversal_separation=float(np.mean(l!=rev)),actual_reciprocal_match=float(np.mean(rev==actual)),formal_reflection_exact=float(np.mean(rev==(l+k//2)%k)) if mode=='paired_parity' else None,held_total=len(l))
    return dict(seed=seed,participants={k:len(v) for k,v in parts.items()},results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();ev,users=load(a.assets/'hapt'/'hapt.zip');out=[]
    for seed in (136101,136111,136121):
        z=run(seed,ev,users);out.append(z);print(z,flush=True)
        a.out.write_text(json.dumps(dict(scope='unlabelled paired measured endpoint halves; even/odd reversal-equivariant latent geometry; reciprocal audit only HELD',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
