"""Wave10: source-group (not repeated-row) split-conformal open-set gate.
Fixed gallery known before calibration. Independent unknown sources draw from
same synthetic world, 256 fit-free calibration IDs and 128 test unknown IDs.
For exchangeable source-group minimum score, strict < kth order statistic
gives marginal false-admission bound k/(m+1) (ties conservative), conditional
on fixed fitted chart and gallery. This is not a bound for distribution shift,
false gallery labels, or adversarial sensor aliasing; we test these explicitly.
"""
import argparse,json
from pathlib import Path
import numpy as np
from pair_geometry import make
from chart_multiview import fit
from chart_anchor_evidence import support
from chart_kernel import normdist
from chart_admission import nearest

def grouped_queries(z,i,j,r,ids,views=6):
    out=[]
    for a in ids:
        rows=[]
        for origin in range(8):
            obs=[z[(i==a)&(j==(origin+k)%8)&(r==2+k)][0] for k in range(views)]
            rows.append(np.mean(obs,axis=0))
        out.append(rows)
    return np.array(out)
def distances(q,s,method):
    v=q.reshape(-1,q.shape[-1])
    d0=normdist(v,s[:,0]);d1=normdist(v,s[:,1])
    if method=='virtual_mean':d=normdist(v,s.mean(1))
    elif method=='spread_sum':d=(d0+d1)/2.
    else:raise ValueError(method)
    a,da,_=nearest(d)
    return a.reshape(q.shape[:2]),da.reshape(q.shape[:2])
def group_threshold(scores,alpha=.01):
    m=len(scores);k=int(np.floor(alpha*(m+1)))
    return (np.sort(scores)[k-1] if k else -np.inf), k/(m+1)
def run(seed,mode):
    x,i,j,r=make(seed,mode,n=448,nrep=8)
    tr=(i<48)&((j-i)%8>=2);z,ctx=fit(x,i,j,tr)
    ids=np.arange(48,64)
    s=support(z,i,j,r,ids,'cross')
    qk=grouped_queries(z,i,j,r,ids)
    qc=grouped_queries(z,i,j,r,np.arange(64,320))
    qu=grouped_queries(z,i,j,r,np.arange(320,448))
    # Synthetic information-theoretic negative: an unknown ID has exactly
    # identical observed inputs to one known ID (sensor alias). Independent
    # metadata would be needed; no geometry alone can distinguish these.
    alias=qk.copy()
    res={}
    for method in ('virtual_mean','spread_sum'):
        ak,dk=distances(qk,s,method);ac,dc=distances(qc,s,method);au,du=distances(qu,s,method)
        aa,da=distances(alias,s,method)
        for gate in ('pooled_row','source_group'):
            if gate=='pooled_row':threshold=float(np.quantile(dc,.01));bound=None
            else:threshold,bound=group_threshold(dc.min(1))
            accept_k=dk<threshold;accept_u=du<threshold;accept_alias=da<threshold
            res[f'{method}_{gate}']=dict(known_top1=float((ids[ak]==ids[:,None]).mean()),
                known_correct_accepted=float((accept_k&(ids[ak]==ids[:,None])).mean()),
                known_wrong_accepted=float((accept_k&(ids[ak]!=ids[:,None])).mean()),
                unknown_row_accept=float(accept_u.mean()),unknown_source_accept=float(np.any(accept_u,1).mean()),
                alias_source_accept=float(np.any(accept_alias,1).mean()),
                cal_unknown_source_accept=float(np.any(dc<threshold,1).mean()),
                formal_marginal_bound=bound,threshold=float(threshold))
    return res
def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[2819,2833,2851,2879,2903]);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    res={m:{str(s):run(s,m) for s in a.seeds} for m in ['additive','overlap','nonlinear']}
    a.output.write_text(json.dumps(res,indent=2))
    for mode,c in res.items():
        print(mode)
        for tag in next(iter(c.values())):
            print(tag,{k:round(float(np.mean([v[tag][k] for v in c.values()])),4) for k in ['known_top1','known_correct_accepted','known_wrong_accepted','unknown_row_accept','unknown_source_accept','alias_source_accept','cal_unknown_source_accept']})
if __name__=='__main__':main()
