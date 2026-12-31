"""Exploratory equal-rank fixed-subspace geometry comparison on actual native receipts."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y279.identify import collect
from ..y276.bank import canonical,digest
from ..y281.moments import TransitionMemory
from ..y270.identify import ANCHORS,LAMBDAS
def basis(rows,mode,seed):
    X=np.stack([r['z1'] for r in rows]);D=np.stack([r['z2']-r['z1'] for r in rows]);xc=X.copy();dc=D.copy()
    for g in ANCHORS:
        i=np.array([r['gain']==g for r in rows]);xc[i]-=xc[i].mean(0);dc[i]-=dc[i].mean(0)
    if mode=='residual':A=D
    elif mode=='input':A=xc
    elif mode=='joint':A=np.r_[xc/max(np.linalg.norm(xc),1e-12),dc/max(np.linalg.norm(dc),1e-12)]
    elif mode=='random':return np.linalg.qr(np.random.default_rng(seed+837).normal(size=(256,8)))[0]
    else:raise ValueError('basis')
    _,s,V=np.linalg.svd(A,full_matrices=False)
    if len(s)<8 or s[7]<=s[0]*1e-8:raise ValueError('unsupported rank')
    return V[:8].T
def run(d):
    rows,checks=collect(d);assert not checks['refused'];seed=d['capture']['seed'];fit=[r for r in rows if r['split']=='fit'];names=list(dict.fromkeys(r['source'] for r in fit))
    raw={}
    for v in d['capture']['rows']:
        raw.setdefault((v['source'],v['gains'][1]),[]).append(dict(sign=v['sign'],pins=v['pins'],vector_sha=v['vectors']['sha256'],winners=v['winners']))
    receipts={k:digest(canonical(dict(owner=d['capture']['owner_pin'],encoder=d['capture']['encoder']['sha256'],source=k[0],gain=k[1],paired=sorted(v,key=lambda x:x['sign'])))) for k,v in raw.items()}
    independent=set(names[:4]);train=set(names[4:]);br=[r for r in fit if r['source'] in independent];fr=[r for r in fit if r['source'] in train];by={k:[r for r in rows if r['split']==k] for k in ('val','gaincal','held')}
    results={}
    def score(p,split):return float(np.mean([np.mean((p(r)-r['z2'])**2) for r in by[split]]))
    for mode in ('residual','input','joint','random'):
        U=basis(br,mode,seed);roles={float(g):TransitionMemory(d['capture']['owner_pin'],str(g),U,capacity=8) for g in ANCHORS}
        for r in fr:
            m=roles[r['gain']];m.replace(r['source'],0,receipts[r['source'],r['gain']],r['z1'][None],r['z2'][None],expected_root=m.root)
        def model(l,clip=True):
            plans={g:m.compile(l,expected_root=m.root,nonexpansive=clip) for g,m in roles.items()}
            def read(r):
                g=r['gain'];i=min(1,max(0,int(np.searchsorted(ANCHORS,g,side='right')-1)));w=(g-ANCHORS[i])/(ANCHORS[i+1]-ANCHORS[i])
                a,b=ANCHORS[i:i+2];q=r['z1']
                return (1-w)*roles[a].predict(q,plans[a],expected_root=roles[a].root)+w*roles[b].predict(q,plans[b],expected_root=roles[b].root)
            return read
        grid=[score(model(l),'val') for l in LAMBDAS];l=LAMBDAS[int(np.argmin(grid))];f=model(l)
        x=np.stack([r['z1'] for r in fr]);dr=np.stack([r['z2']-r['z1'] for r in fr])
        results[mode]=dict(ridge=l,val_grid=grid,gaincal=score(f,'gaincal'),held=score(f,'held'),
                           residual_energy=float(np.sum((dr@U)**2)/max(np.sum(dr**2),1e-30)),input_energy=float(np.sum((x@U)**2)/max(np.sum(x*x),1e-30)))
        if mode in ('joint','residual'):
            unclipped=[score(model(l,False),'val') for l in LAMBDAS];ll=LAMBDAS[int(np.argmin(unclipped))];f2=model(ll,False)
            results[mode]['posthoc_unclipped']=dict(ridge=ll,val_grid=unclipped,gaincal=score(f2,'gaincal'),held=score(f2,'held'))
    # Full-dimensional state control using same eight fit sources, own validation grid.
    # Formula is identical to Y279 last model but no hardcoded 12-source assertion.
    from ..y280.dynamics import ridge
    def full(l):
        params=[]
        for g in ANCHORS:
            rr=[r for r in fr if r['gain']==g];x=np.stack([r['z1'] for r in rr]);y=np.stack([r['z2']-r['z1'] for r in rr]);mx=x.mean(0);my=y.mean(0);A=ridge(x-mx,y-my,l)
            params.append((mx,my,A))
        def read(r):
            g=r['gain'];i=min(1,max(0,int(np.searchsorted(ANCHORS,g,side='right')-1)));w=(g-ANCHORS[i])/(ANCHORS[i+1]-ANCHORS[i]);q=r['z1']
            a,b,A=params[i];c,d,B=params[i+1];return q+(1-w)*(b+(q-a)@A)+w*(d+(q-c)@B)
        return read
    grid=[score(full(l),'val') for l in LAMBDAS];l=LAMBDAS[int(np.argmin(grid))];f=full(l)
    results['full']=dict(ridge=l,val_grid=grid,gaincal=score(f,'gaincal'),held=score(f,'held'))
    results['identity']=dict(gaincal=score(lambda r:r['z1'],'gaincal'),held=score(lambda r:r['z1'],'held'))
    gate=all(results['joint']['gaincal']<v['gaincal'] and results['joint']['held']<v['held'] for k,v in results.items() if k!='joint')
    return dict(seed=seed,gate=gate,results=results)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(p.read_text())) for p in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
