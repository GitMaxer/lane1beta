"""Actual P333 physical feature vectors with constructed high-support scores, not native semantics."""
from pathlib import Path
import argparse,json,time,statistics
from hashlib import sha256
import numpy as np
import torch

def digest(x):return sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def run(source,n,cap,canonical=False):
    r=json.loads(source.read_text())['result'];X=torch.as_tensor(np.asarray([x['structured']for x in r['capture_receipts']],dtype=np.float32));assert X.shape==(64,32)
    V=50257; rng=np.random.default_rng(345+n+int(cap));d=torch.zeros(32,V);s=torch.zeros(32,0);cols=[];mapping={};trace_equal=0;top_equal=0;post_top_equal=0;clip_d=0;clip_s=0;max_score=0.;max_post=0.;max_tau=0.; times=[0.,0.]
    for step in range(n):
        x=X[step%64];y=int((step*37+113)%V);idx=rng.choice(V,12,replace=False);base=torch.full((V,),-4.,dtype=torch.float32);base[idx]=torch.as_tensor(rng.uniform(0,3,len(idx)),dtype=torch.float32)
        t=time.perf_counter();a=base+x@d;times[0]+=time.perf_counter()-t
        t=time.perf_counter();b=base.clone()
        if cols:b[cols]+=x@s
        times[1]+=time.perf_counter()-t
        max_score=max(max_score,float((a-b).abs().max()));top_equal+=int(a.argmax()==b.argmax())
        def rival(z):
            v=float(z[y]);z=z.clone();z[y]=-torch.inf;k=int(z.argmax());return k,min(8.,max(0.,1.+float(z[k])-v)/max(2.*float(x.square().sum()),1e-12))
        kd,td=rival(a);ks,ts=rival(b);trace_equal+=int(kd==ks);max_tau=max(max_tau,abs(td-ts))
        t=time.perf_counter()
        if td>0:
            d[:,y].add_(x,alpha=td);d[:,kd].add_(x,alpha=-td)
            if canonical:
                ids=torch.nonzero(d.abs().amax(0)>0).flatten();norm=float(d[:,ids].double().square().sum().sqrt())
            else:norm=float(d.norm())
            factor=min(1.,cap/max(norm,1e-12));clip_d+=int(factor<1.);d.mul_(factor)
        times[0]+=time.perf_counter()-t
        t=time.perf_counter()
        if ts>0:
            for k in (y,ks):
                if k not in mapping:mapping[k]=len(cols);cols.append(k);s=torch.cat((s,torch.zeros(32,1)),1)
            s[:,mapping[y]].add_(x,alpha=ts);s[:,mapping[ks]].add_(x,alpha=-ts)
            if canonical:
                order=np.argsort(cols);norm=float(s[:,order].double().square().sum().sqrt())
            else:norm=float(s.norm())
            factor=min(1.,cap/max(norm,1e-12));clip_s+=int(factor<1.);s.mul_(factor)
        times[1]+=time.perf_counter()-t
        aa=base+x@d;bb=base.clone()
        if cols:bb[cols]+=x@s
        max_post=max(max_post,float((aa-bb).abs().max()));post_top_equal+=int(aa.argmax()==bb.argmax())
    reconstructed=torch.zeros_like(d);reconstructed[:,cols]=s
    return dict(n=n,cap=cap,canonical_norm=canonical,actual_feature_pin=digest(X),support=len(cols),rival_equal=trace_equal,pre_top1_equal=top_equal,post_top1_equal=post_top_equal,clip_dense=clip_d,clip_sparse=clip_s,max_score_abs=max_score,max_post_score_abs=max_post,max_tau_abs=max_tau,max_weight_abs=float((d-reconstructed).abs().max()),dense_norm=float(d.norm()),sparse_norm=float(s.norm()),dense_bytes=d.numel()*4,sparse_array_bytes=s.numel()*4+8*len(cols),dense_update_score_seconds=times[0],sparse_update_score_seconds=times[1],dense_pin=digest(d),reconstructed_pin=digest(reconstructed))

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
    rows=[]
    for n,cap in ((128,8.),(512,8.),(1024,24.),(2048,24.)):
        for mode in (False,True):
            x=run(a.source,n,cap,mode);rows.append(x);print(n,cap,mode,x['support'],x['clip_dense'],x['clip_sparse'],x['max_weight_abs'],x['post_top1_equal'],flush=True)
    a.out.write_text(json.dumps(dict(scope='P345_actual_features_constructed_scores',physical_ticks=0,rows=rows),indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
