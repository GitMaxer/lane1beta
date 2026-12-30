"""Wave06: nonlinear local mapping from sensory observations to stable shared anchors.
Disjoint identity groups fit48 / model-select16 / calibration-known16 /
calibration-unknown16 / test-known16 / test-unknown16. Model hyperparameters
selected on model-select only; thresholds from calibration only. Five new seeds.
No latent source coordinates, context labels at query, or target answers.
"""
import argparse,json
from pathlib import Path
import numpy as np
from pair_geometry import make,ridge,axes,score
from chart_consensus import spectral_consensus
from chart_geometry import fit_reg
from chart_admission import calibrate,policy,nearest

def normdist(x,y):
    return np.maximum((x*x).sum(1)[:,None]+(y*y).sum(1)[None,:]-2*x@y.T,0)

def fit_krr(x,t,width,reg):
    ds=normdist(x,x)
    sigma=float(np.median(ds[ds>0]))*width
    k=np.exp(-ds/max(sigma,1e-12))
    w=np.linalg.solve(k+reg*np.eye(len(k)),t)
    return (x.copy(),sigma,w)
def predict_krr(model,x):
    centers,sigma,w=model
    return np.exp(-normdist(x,centers)/sigma)@w

def sensory_maps(x,i,j,tr):
    x=x-x[tr].mean(0)
    z=np.column_stack([x,np.ones(len(x))])
    w=ridge(x[tr],j[tr],np.arange(8),reg=.3)
    pred=np.argmax(z@w,1)
    target=spectral_consensus(x,i,j,tr,12)
    out={}
    base=axes(x[tr],i[tr],12)
    out['paired']=x@base
    for targetname,tar in [('anchor',target),('onehot',np.eye(48))]:
        for reg in [.2,2.,20.]:
            maps=[fit_reg(x[tr&(j==q)],tar[i[tr&(j==q)]],reg) for q in range(8)]
            out[f'ridge_{targetname}_{reg}']=np.einsum('nd,ndk->nk',z,np.stack(maps)[pred])
        for width in [.25,1.,4.]:
            for reg in [.01,.1,1.]:
                result=np.zeros((len(x),tar.shape[1]))
                for q in range(8):
                    mask=tr&(j==q)
                    model=fit_krr(x[mask],tar[i[mask]],width,reg)
                    result[pred==q]=predict_krr(model,x[pred==q])
                out[f'kernel_{targetname}_{width}_{reg}']=result
    return out,pred

def evidence(z,i,support,query,ids):
    cent=np.stack([z[support&(i==a)].mean(0) for a in ids])
    d=normdist(z[query],cent)
    a,da,ma=nearest(d)
    return dict(correct=ids[a]==i[query],dist=da,margin=ma)
def select_model(out,i,support,query,ids,kind):
    # Choose coverage-free top1 on model-selection known identities only.
    names=sorted(n for n in out if n.startswith(kind+'_'))
    acc={n:float(evidence(out[n],i,support,query,ids)['correct'].mean()) for n in names}
    return max(names,key=lambda n:acc[n]),acc

def reject_cal(k,u):
    ds=k['dist'];d=u['dist']
    candidates=np.r_[-1.,np.quantile(ds,np.linspace(0,1,100)),np.inf]
    return float(max(( ((ds<=t)&k['correct']).mean(),-(d<=t).mean(),-t,t)
                      for t in candidates if (d<=t).mean()<=.01)[-1])

def run(seed,mode):
    x,i,j,r=make(seed,mode,n=128)
    tr=(i<48)&((j-i)%8>=2);sel=(i>=48)&(i<64)
    ck=(i>=64)&(i<80);cu=(i>=80)&(i<96)
    tk=(i>=96)&(i<112);tu=i>=112
    sup=(j==i%8)&(r<2);qry=j!=i%8
    out,pred=sensory_maps(x,i,j,tr)
    selected={};model_selection={}
    for kind in ('ridge_anchor','ridge_onehot','kernel_anchor','kernel_onehot'):
        name,acc=select_model(out,i,sel&sup,sel&qry,np.arange(48,64),kind)
        selected[kind]=name;model_selection[kind]=acc
    selected['paired']='paired'
    res={}
    for kind,name in selected.items():
        z=out[name]
        kc=evidence(z,i,ck&sup,ck&qry,np.arange(64,80));uc=evidence(z,i,ck&sup,cu,np.arange(64,80))
        kt=evidence(z,i,tk&sup,tk&qry,np.arange(96,112));ut=evidence(z,i,tk&sup,tu,np.arange(96,112))
        t=reject_cal(kc,uc);a=kt['dist']<=t;b=ut['dist']<=t
        res[kind]={'selected':name,'top1':float(kt['correct'].mean()),
                   'correct_accepted':float((a&kt['correct']).mean()),
                   'wrong_accepted':float((a&~kt['correct']).mean()),
                   'unknown_accepted':float(b.mean()),'cal_fpr':float((uc['dist']<=t).mean()),
                   'threshold':None if not np.isfinite(t) else t,
                   'model_select_top1':None if kind=='paired' else model_selection[kind][name]}
    return {'models':res,'test_context_accuracy':float((pred[tk&qry]==j[tk&qry]).mean()),'model_selection':model_selection}

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[2473,2503,2521,2539,2551]);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    res={m:{str(s):run(s,m) for s in a.seeds} for m in ['additive','overlap','nonlinear']}
    a.output.write_text(json.dumps(res,indent=2))
    for mode,c in res.items():
        print(mode)
        for tag in next(iter(c.values()))['models']:
            print(tag,{k:round(float(np.mean([v['models'][tag][k] for v in c.values()])),4) for k in ['top1','correct_accepted','wrong_accepted','unknown_accepted','cal_fpr']})
if __name__=='__main__':main()
