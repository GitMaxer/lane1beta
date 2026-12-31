"""M246 adaptive recruitment of reliable physical source directions.
FIT out-of-actor covariance determines 14D chart; each query recruits at
most k active coordinates based on predicted magnitude/reliability, not
future observations. Compare fixed, predicted top-k, random, norm-matched
sparse input; CAL selection independent of HELD. Numeric physical effect
only, no hardware energy claim or semantic output.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .benchmark_kit_prospective_field_probe import source_fields
def run(seed,X,Yraw,B,G):
    model=source_fields(seed,X,Yraw,B,G);fi,ca,he=model['fi'],model['ca'],model['he'];Y=Yraw/model['scale'];base=model['base'];p=model['pred'];sham=model['sham'];V=model['bases']['reliable']
    def weights(ix):
        _,rev,cnt=np.unique(G[ix],return_inverse=True,return_counts=True);return 1/cnt[rev]
    def loss(a,ix):return float(np.average(np.mean((a-Y[ix])**2,axis=1),weights=weights(ix)))
    d=(p-base)@V;s=(sham-base)@V;E=(Y[fi]-base[fi])@V;F=(Y[fi]-p[fi])@V;w=weights(fi)
    utility=np.maximum(np.average(E**2-F**2,axis=0,weights=w),0)
    rng=np.random.default_rng(seed+246031);rkeys=rng.random(d.shape)
    def mask(x,mode,k):
        if mode=='fixed':key=np.broadcast_to(utility,x.shape)
        elif mode=='amplitude':key=abs(x)
        elif mode=='utility':key=abs(x)*np.sqrt(utility)
        elif mode=='random':key=rkeys
        else:raise ValueError('unsupported selection')
        order=np.argsort(-key,axis=1,kind='stable')[:,:k]
        m=np.zeros(x.shape,bool);np.put_along_axis(m,order,True,axis=1);return m
    def output(q,mode,k,match):
        z=q*mask(q,mode,k)
        if match:z*=np.linalg.norm(q,axis=1,keepdims=True)/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
        return z
    out={}
    for k in (2,4,8,14):
        arms={}
        for mode in ('fixed','amplitude','utility','random'):
            for match in (False,True):
                z=output(d,mode,k,match);zs=output(s,mode,k,match);t=base+z@V.T;wrong=base+zs@V.T
                name=mode+('_matched' if match else '')
                den=np.sum(d[he]**2,axis=1);num=np.sum(z[he]**2,axis=1)
                # Absolute L2 coordinate energy and active logical axes,
                # not measured energy. Match mode only equalizes the norm.
                arms[name]=dict(cal_mse=loss(t[ca],ca),held_mse=loss(t[he],he),mispaired_held=loss(wrong[he],he),mean_energy_ratio=float(np.mean(num/np.maximum(den,1e-12))),active_axes=int(np.max(np.count_nonzero(z[he],axis=1))))
        choice=min(arms,key=lambda k:arms[k]['cal_mse']);out[str(k)]=dict(selected=choice,arms=arms)
    return dict(seed=seed,groups=model['groups'],base_mse=loss(base[he],he),full_rank14_mse=loss(base[he]+d[he]@V.T,he),arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);panels=[]
    for seed in range(217101,217152,10):
        r=run(seed,X,Y,B,G);panels.append(r);print(seed,r['base_mse'],r['full_rank14_mse'],{k:(z['selected'],z['arms'][z['selected']]['held_mse']) for k,z in r['arms'].items()},flush=True)
    a.out.write_text(json.dumps(dict(scope='FIT reliability chart, query-dependent active direction recruitment, source mispair, fixed group CAL, independent HELD 47D reconstruction; numeric coordinates not native power',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_windows=len(X),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
