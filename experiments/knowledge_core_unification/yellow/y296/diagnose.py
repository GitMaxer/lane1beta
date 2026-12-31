"""Exploratory physically observed event-age subspace novelty; no future prediction."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y268.audit import decode
from ..y280.receipts import paired

def geometry(rows,field):
    # Only early fit events determine the subspace and numerical rank.
    fit=np.stack([r[field] for r in rows if r['split']=='fit'])
    x=fit[:,:3].reshape(-1,fit.shape[-1]);_,s,V=np.linalg.svd(x,full_matrices=False)
    energy=np.cumsum(s*s)/np.sum(s*s)
    ranks=dict(rank8=min(8,len(s)),energy99999=int(np.searchsorted(energy,.99999)+1),relative1e5=int(np.count_nonzero(s>=s[0]*1e-5)))
    out={}
    for mode,k in ranks.items():
        U=V[:k].T;np.testing.assert_allclose(U.T@U,np.eye(k),atol=2e-12,rtol=0.)
        e={}
        for part in ('fit','val','gaincal','held'):
            z=np.stack([r[field] for r in rows if r['split']==part]);co=z@U;proj=co@U.T;res=z-proj
            norm=np.sum(z*z,axis=(0,2));lost=np.sum(res*res,axis=(0,2))
            np.testing.assert_allclose(norm,np.sum(proj*proj,axis=(0,2))+lost,rtol=1e-12,atol=1e-12)
            e[part]=dict(fraction=(lost/np.maximum(norm,1e-30)).tolist(),mse=np.mean(res*res,axis=(0,2)).tolist())
        out[mode]=dict(rank=k,early_fit_energy=float(energy[k-1]),splits=e)
    return out

def run(d):
    rows,checks=paired(d)
    if checks['refused']:return dict(seed=d['capture']['seed'],checks=checks,status='phase_refused')
    pairs={}
    for r in d['capture']['rows']:
        pairs.setdefault((r['split'],r['source'],r['gains'][1]),{})[r['sign']]=r
    for v in rows:
        a,b=pairs[v['split'],v['source'],v['gain']][-1],pairs[v['split'],v['source'],v['gain']][1]
        idx=np.array(v['event_ticks'])-1
        aa,bb=decode(a['raw'])[idx].astype(float),decode(b['raw'])[idx].astype(float)
        v['raw']=(bb-aa)/2
        W=decode(d['capture']['encoder']).astype(float);np.testing.assert_allclose(v['raw']@W,v['z'],atol=2e-6,rtol=1e-5)
    supports={}
    for part in ('fit','val','gaincal','held'):
        z=np.stack([r['raw'] for r in rows if r['split']==part])
        # Label this as odd-response coordinate support, not physical final-source identity.
        threshold=np.max(abs(z),axis=(1,2),keepdims=True)*1e-5
        support=abs(z)>threshold;early=np.any(support[:,:3],axis=1);late=support[:,3]
        novel=late&~early
        supports[part]=dict(rows=len(z),new_coordinate_counts=novel.sum(1).tolist(),novel_last_energy_fraction=float(np.sum(z[:,3]**2*novel)/np.sum(z[:,3]**2)),last_odd_support=int(late.sum()))
    return dict(seed=d['capture']['seed'],checks=checks,status='exploratory',raw=geometry(rows,'raw'),projected=geometry(rows,'z'),support=supports)

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(v.read_text())) for v in a.paths];a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for v in res:
        print(v['seed'],{k:{m:(z['rank'],z['splits']['held']['fraction']) for m,z in v[k].items()} for k in ('raw','projected')},v['support']['held'])
if __name__=='__main__':main()
