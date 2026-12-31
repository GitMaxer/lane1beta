"""Conditional first-transition diagnosis: antipodal even state as observed context."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y268.audit import decode
from ..y279.identify import collect
from ..y280.receipts import paired
from ..y270.identify import ANCHORS,LAMBDAS
MODES={'odd_even':('z1','even'),'odd':('z1',),'even':('even',),'sham':('z1','even'),'odd_ref':('z1','z0'),'odd_input':('z1','input'),'direct':('input',),'mean':('z1',),'identity':('z1',)}

def rows(d):
    if d['capture']['seed'] in (21701,21703,21707):
        r,checks=collect(d)
    else:
        rr,checks=paired(d);r=[dict(split=v['split'],source=v['source'],gain=v['gain'],z0=v['ref'],z1=v['z'][0],z2=v['z'][1],input=v['input'],events=[v['reference_tick'],*v['event_ticks']]) for v in rr]
    if checks['refused']:return [],checks
    pairs={}
    for v in d['capture']['rows']:pairs.setdefault((v['split'],v['source'],v['gains'][1]),{})[v['sign']]=v
    for v in r:
        a,b=pairs[v['split'],v['source'],v['gain']][-1],pairs[v['split'],v['source'],v['gain']][1]
        tick=v['events'][1]-1
        assert a['winners'][tick]>0 and b['winners'][tick]>0
        m=decode(a['vectors'])[tick].astype(float);p=decode(b['vectors'])[tick].astype(float)
        np.testing.assert_array_equal((p-m)/2,v['z1']);v['even']=(p+m)/2
    return r,checks

class Model:
    def __init__(self,rr,mode,l,svd=False):
        self.mode=mode;self.params=[]
        for g in ANCHORS:
            r=[v for v in rr if v['gain']==g];assert len(r)==12
            raw=[np.stack([v[k] for v in r]) for k in MODES[mode]]
            if mode=='sham':raw[1]=np.roll(raw[1],5,axis=0)
            mu=[x.mean(0) for x in raw];scale=[max(float(np.sqrt(np.mean(np.sum((x-m)**2,axis=1)))),1e-12) for x,m in zip(raw,mu)]
            X=np.column_stack([(x-m)/s for x,m,s in zip(raw,mu,scale)])/np.sqrt(len(raw))
            Y=np.stack([v['z2'] if mode=='direct' else v['z2']-v['z1'] for v in r]);my=Y.mean(0);Y=Y-my
            if mode in ('identity','mean'):P=np.zeros((X.shape[1],Y.shape[1]))
            elif svd:
                U,s,V=np.linalg.svd(X,full_matrices=False);P=(V.T*(s/(s*s+l)))@(U.T@Y)
            else:P=X.T@np.linalg.solve(X@X.T+l*np.eye(len(X)),Y)
            self.params.append((mu,scale,my,P))
    def read(self,r):
        if self.mode=='identity':return r['z1']
        g=r['gain'];i=min(1,max(0,int(np.searchsorted(ANCHORS,g,side='right')-1)));a=(g-ANCHORS[i])/(ANCHORS[i+1]-ANCHORS[i]);assert 0<=a<=1
        def pred(k):
            mu,s,my,P=self.params[k];x=np.concatenate([(r[k]-m)/v for k,m,v in zip(MODES[self.mode],mu,s)])/np.sqrt(len(mu));return x@P+my
        v=(1-a)*pred(i)+a*pred(i+1)
        return v if self.mode=='direct' else r['z1']+v

def evaluate(r):
    by={p:[v for v in r if v['split']==p] for p in ('fit','val','gaincal','held')};assert list(map(len,by.values()))==[36,24,8,8]
    out={};largest=0.;n=0
    def score(m,k):return float(np.mean([np.mean((m.read(x)-x['z2'])**2) for x in by[k]]))
    for mode in MODES:
        models=[Model(by['fit'],mode,l) for l in LAMBDAS];grid=[score(m,'val') for m in models]
        i=int(np.argmin(grid));m=models[i];audit=Model(by['fit'],mode,LAMBDAS[i],svd=True)
        for k in ('val','gaincal','held'):
            for x in by[k]:
                v=m.read(x);w=audit.read(x);np.testing.assert_allclose(v,w,atol=2e-10,rtol=1e-7);n+=v.size;largest=max(largest,float(np.max(abs(v-w))))
        out[mode]=dict(ridge=LAMBDAS[i],val_grid=grid,gaincal=score(m,'gaincal'),held=score(m,'held'))
    gate=all(out['odd_even'][k]<v[k] for mode,v in out.items() if mode!='odd_even' for k in ('gaincal','held'))
    return dict(models=out,gate=gate,svd_coordinate_checks=n,max_svd_delta=largest)

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[]
    for f in a.paths:
        d=json.loads(f.read_text());r,checks=rows(d);q=evaluate(r) if r else None;res.append(dict(seed=d['capture']['seed'],checks=checks,evaluation=q))
        print(res[-1]['seed'],q and q['gate'],q and {m:(v['gaincal'],v['held']) for m,v in q['models'].items()})
    a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
