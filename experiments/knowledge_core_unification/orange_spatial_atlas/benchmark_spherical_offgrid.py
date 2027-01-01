"""A97 paired offgrid refinement vs A96 frozen grid, same actual mixtures.
CAL only selector of threshold and angular exclusion; unknown count.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from .benchmark_wisdm_gravity_transport import load,PIN
from .benchmark_spherical_mixture_atlas import spherical,mixtures,trace
from .spherical_atlas import fibonacci
from .spherical_offgrid import offgrid_trace,read_trace
def score(target,v):
    if not len(v):return (0,0,len(target),0)
    d=np.degrees(np.arccos(np.clip(target@v.T,-1,1)));i,j=linear_sum_assignment(d);tp=int(np.sum(d[i,j]<=8.))
    return tp,len(v)-tp,len(target)-tp,int(tp==len(v)==len(target))
def stats(rows,threshold,grid,off):
    counts=[]
    for x,tr,near in rows:
        if off:v=read_trace(tr,threshold)
        else:
            ix=[]
            for a,s in tr:
                if s<threshold:break
                ix.append(a)
            v=grid[ix]
        counts.append(score(x,v))
    tp,fp,fn,exact=map(int,np.sum(counts,axis=0));return dict(tp=tp,fp=fp,fn=fn,exact=exact,n=len(rows),f1=2*tp/max(2*tp+fp+fn,1))
def rows_for(b,G,grid,M,noise,seed,off,exclude=5.,peel=True):
    rng=np.random.default_rng(seed);out=[]
    for x,w,near,ix in M:
        q=w@b.encode(x);n=rng.normal(size=len(q));q=q+n*(noise*np.linalg.norm(q)/np.linalg.norm(n))
        t=offgrid_trace(b,G,grid,q,.2,exclude)if off else trace(G,grid,q,.2,peel)
        out.append((x,t,near))
    return out
def run(row,rec):
    seed=row['seed'];rng=np.random.default_rng(seed);u=np.array([r[0]for r in rec]);p=rng.permutation(np.array(sorted(set(u))))
    cal=np.flatnonzero(np.isin(u,p[:25]));held=np.flatnonzero(np.isin(u,p[25:]));C=mixtures(rec,cal,seed+1);H=mixtures(rec,held,seed+2);grid=fibonacci(4096);out=[]
    for width in (256,512):
        orig=next(r for r in row['results']if r['width']==width and r['mode']=='sphere')
        b=spherical(width,orig['rate']);G=b.encode(grid);opts=[]
        for exclude in (2.,5.):
            calrows=[rows_for(b,G,grid,C,n,seed+10,True,exclude)for n in (0.,.25)]
            for thr in (.25,.4,.55,.7,.85,1.):
                opts.append((np.mean([stats(q,thr,grid,True)['f1']for q in calrows]),exclude,thr))
        util,ex,thr=max(opts,key=lambda x:(x[0],x[2],x[1]));panel=[]
        for n in (0.,.25,.5):
            fixed=rows_for(b,G,grid,H,n,seed+11,False,peel=orig['peel']);off=rows_for(b,G,grid,H,n,seed+11,True,ex)
            f=stats(fixed,orig['threshold'],grid,False);z=stats(off,thr,grid,True)
            near=[q for q in off if q[2]<12];near0=[q for q in fixed if q[2]<12]
            panel.append(dict(noise=n,fixed=f,refined=z,near_fixed=stats(near0,orig['threshold'],grid,False),near_refined=stats(near,thr,grid,True),
                accepted_steps=sum(sum(v[-1]for v in tr)for x,tr,near in off)))
        result=dict(width=width,rate=orig['rate'],cal_f1=float(util),exclude=ex,threshold=thr,held=panel);out.append(result);print(seed,result,flush=True)
    return dict(seed=seed,results=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    rec,miss=load(a.root);out=[]
    for row in json.loads(Path(__file__).with_name('A96_RESULTS.json').read_text())['rows']:
        out.append(run(row,rec));Path(__file__).with_name('A97_RESULTS.json').write_text(json.dumps(dict(scope='Same actual WISDM observed-direction mixtures A96; analytic SO3 tangent Jacobian Gauss-Newton offgrid refinement, nonnegative amplitudes, monotonic residual, unknown-k CAL only',archive=PIN,source='https://doi.org/10.24432/C5HK59',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
