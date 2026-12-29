"""Wave05: dual-witness open-set admission for local contextual charts.
Five disjoint entity sets: fit48, cal known16, cal unknown16, test known16,
test unknown16. Calibration threshold is optimized only on cal known/unknown.
Candidate match must agree with *different* reverse sensory reconstruction
witness; not statistically independent (trained same data), no semantics claim.
"""
import argparse,json
from pathlib import Path
import numpy as np
from pair_geometry import make
from chart_consensus import spectral_consensus
from chart_geometry import fit_reg
from pair_geometry import ridge

def nearest(d):
    idx=np.argsort(d,axis=1)
    return idx[:,0],d[np.arange(len(d)),idx[:,0]],d[np.arange(len(d)),idx[:,1]]-d[np.arange(len(d)),idx[:,0]]

def fit(x,i,j,tr):
    x=x-x[tr].mean(0)
    z=np.column_stack([x,np.ones(len(x))])
    anchor=spectral_consensus(x,i,j,tr,12)
    w=ridge(x[tr],j[tr],np.arange(8),reg=.3)
    pred=np.argmax(z@w,axis=1)
    inv=np.stack([fit_reg(x[tr&(j==q)],anchor[i[tr&(j==q)]],2.) for q in range(8)])
    rev=np.stack([fit_reg(anchor[i[tr&(j==q)]],x[tr&(j==q)],2.) for q in range(8)])
    coord=np.einsum('nd,ndk->nk',z,inv[pred])
    return x,coord,pred,rev

def evidence(x,coord,pred,rev,i,support,query,ids):
    cent=np.stack([coord[support&(i==a)].mean(0) for a in ids])
    d=((coord[query,None,:]-cent[None,:,:])**2).sum(-1)
    a,da,ma=nearest(d)
    zz=np.column_stack([cent,np.ones(len(cent))])
    proposed=np.einsum('cd,ndk->nck',zz,rev[pred[query]])
    recon=((x[query,None,:]-proposed)**2).sum(-1)
    b,db,mb=nearest(recon)
    return {'correct':ids[a]==i[query],'r_correct':ids[b]==i[query],
            'agree':a==b,'dist':da,'margin':ma,'reverse_dist':db,'reverse_margin':mb,
            'reverse_of_a':recon[np.arange(len(recon)),a]}
def policy(e,conf,t1,t2):
    if conf=='chart': return e['dist']<=t1
    if conf=='reverse':return e['reverse_dist']<=t1
    if conf=='dual':
        return e['agree']&(e['dist']<=t1)&(e['reverse_of_a']<=t2)
    if conf=='dual_margin':
        return e['agree']&(e['dist']<=t1)&(e['margin']>=t2)
    raise ValueError(conf)

def calibrate(k,u,method):
    # Fixed quantile grid, restrict *empirical* calibration false accept to <=1%.
    # None of these thresholds claims formal population guarantee.
    key='reverse_dist' if method=='reverse' else 'dist'
    vals=np.concatenate([[0.],np.quantile(k[key],np.linspace(0,1,41)),[np.inf]])
    if method=='dual': v2=np.concatenate([[0.],np.quantile(k['reverse_of_a'],np.linspace(0,1,21)),[np.inf]])
    elif method=='dual_margin': v2=np.concatenate([[-np.inf],np.quantile(k['margin'],np.linspace(0,1,21)),[np.inf]])
    else: v2=[0.]
    best=(-1.,-1.,None)
    correct=k['r_correct'] if method=='reverse' else k['correct']
    for a in vals:
        for b in v2:
            accept=policy(k,method,a,b);bad=policy(u,method,a,b)
            fpr=float(bad.mean())
            if fpr>.01:continue
            val=float(np.mean(accept&correct))
            if (val,-fpr)>best[:2]:best=(val,-fpr,(float(a),float(b)))
    if best[2] is None: return (0.,0.)
    return best[2]
def run(seed,mode):
    x,i,j,r=make(seed,mode,n=112)
    tr=(i<48)&((j-i)%8>=2)
    x,coord,pred,rev=fit(x,i,j,tr)
    cf=(i>=48)&(i<64);cu=(i>=64)&(i<80)
    tf=(i>=80)&(i<96);tu=i>=96
    support=(j==i%8)&(r<2); query=j!=i%8
    kc=evidence(x,coord,pred,rev,i,cf&support,cf&query,np.arange(48,64))
    uc=evidence(x,coord,pred,rev,i,cf&support,cu,np.arange(48,64))
    kt=evidence(x,coord,pred,rev,i,tf&support,tf&query,np.arange(80,96))
    ut=evidence(x,coord,pred,rev,i,tf&support,tu,np.arange(80,96))
    out={}
    for m in ['chart','reverse','dual','dual_margin']:
        a,b=calibrate(kc,uc,m)
        aa=policy(kt,m,a,b);bb=policy(ut,m,a,b)
        c=kt['r_correct'] if m=='reverse' else kt['correct']
        out[m]={'test_correct_accepted':float(np.mean(aa&c)),
                'test_wrong_accepted':float(np.mean(aa&~c)),
                'test_unknown_accepted':float(np.mean(bb)),
                'test_known_accept':float(np.mean(aa)),
                'cal_unknown_accept':float(np.mean(policy(uc,m,a,b))),
                'threshold1':None if not np.isfinite(a) else a,
                'threshold2':None if not np.isfinite(b) else b}
    return {'chart_top1':float(np.mean(kt['correct'])),
            'reverse_top1':float(np.mean(kt['r_correct'])),
            'known_agreement':float(np.mean(kt['agree'])),
            'unknown_agreement':float(np.mean(ut['agree'])),
            'policies':out}
def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[2381,2399,2411,2437,2459]);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    res={m:{str(s):run(s,m) for s in a.seeds} for m in ['additive','overlap','nonlinear']}
    a.output.write_text(json.dumps(res,indent=2))
    for mode,c in res.items():
        print(mode,{k:round(float(np.mean([v[k] for v in c.values()])),4) for k in ['chart_top1','reverse_top1','known_agreement','unknown_agreement']})
        for method in next(iter(c.values()))['policies']:
            print(method,{k:round(float(np.mean([v['policies'][method][k] for v in c.values()])),4) for k in ['test_correct_accepted','test_wrong_accepted','test_unknown_accepted','cal_unknown_accept']})
if __name__=='__main__':main()
