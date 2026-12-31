"""Audit antipodal native receipts and fit strictly detached odd-response maps."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from ..y268.audit import decode
from ..y270.identify import Response,ANCHORS,LAMBDAS,MODES
SEEDS=(21701,21703,21707)
SPLITS=('fit','val','gaincal','held')
COUNTS=(12,8,8,8)
MID=(.4,.5,.6,.7)

def paired(d):
    assert d['assets']=={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
    c=d['capture'];W=decode(c['encoder']);assert W.shape==(128,256)
    assert c['seed'] in SEEDS and c['physical_ticks']==1216 and c['rollback_exact'] and c['native_projection_verified'] and c['no_native_training']
    rows=c['rows'];assert len(rows)==152
    sets=[[{key(r) for r in rows if r['split']==k} for k in SPLITS] for key in (lambda r:r['source'],lambda r:r['cue'])]
    assert list(map(len,sets[0]))==list(COUNTS) and list(map(len,sets[1]))==[2]*4
    pins=[{json.dumps(p,sort_keys=True) for r in rows if r['split']==k for p in r['pins']} for k in SPLITS]
    for collection in (*sets,pins):assert not any(collection[i]&collection[j] for i in range(len(collection)) for j in range(i))
    groups={};ticks=0;projerr=0.;silents=0
    for r in rows:
        a=decode(r['raw']);b=decode(r['vectors']);w=np.array(r['winners']);u=decode(r['inputs']);cue=decode(r['cue_vector'])
        assert a.shape==(8,128) and b.shape==(8,256) and w.shape==(8,) and u.shape==(2,64) and cue.shape==(64,)
        assert np.all((w>=0)&(w<=128)) and len({json.dumps(p,sort_keys=True) for p in r['pins']})>=2 and r['sign'] in (-1,1) and r['gains'][0]==.2
        g=r['gains'][1];assert g in (ANCHORS if r['split'] in ('fit','val') else MID)
        np.testing.assert_allclose(np.linalg.norm(u,axis=1),np.linalg.norm(cue),atol=2e-6,rtol=2e-6)
        np.testing.assert_allclose(u@cue/(np.linalg.norm(cue)**2),np.sqrt(1-np.array(r['gains'])**2),atol=2e-6,rtol=1e-6)
        y=(a*(w>0)[:,None])@W;projerr=max(projerr,float(np.max(abs(y-b))))
        np.testing.assert_allclose(y,b,atol=2e-6,rtol=1e-6);assert np.all(b[w==0]==0)
        ticks+=8;silents+=int((w==0).sum());k=(r['split'],r['source'],g)
        pair=groups.setdefault(k,{});assert r['sign'] not in pair
        pair[r['sign']]=(r,b,w,u,cue)
    assert ticks==c['physical_ticks'] and len(groups)==76
    result=[];ref={};refused=[]
    for (split,source,g),pair in groups.items():
        assert set(pair)=={-1,1}
        minus,bm,wm,um,cm=pair[-1];plus,bp,wp,up,cp=pair[1]
        assert minus['pins']==plus['pins'] and minus['cue']==plus['cue'] and minus['ids']==plus['ids']
        np.testing.assert_array_equal(cm,cp)
        np.testing.assert_allclose((up+um)/2,np.sqrt(1-np.array([.2,g])[:,None]**2)*cp,atol=2e-6,rtol=1e-6)
        np.testing.assert_allclose((up[1]-um[1])/(2*g),(up[0]-um[0])/(2*.2),atol=2e-6,rtol=1e-6)
        inds=[]
        for start in (0,4):
            im=np.flatnonzero(wm[start:start+4]>0);ip=np.flatnonzero(wp[start:start+4]>0)
            if not len(im) or not len(ip) or im[0]!=ip[0]:break
            inds.append(int(start+im[0]))
        if len(inds)!=2:
            refused.append(dict(split=split,source=source,gain=g));continue
        odd=(bp[inds].astype(float)-bm[inds].astype(float))/2
        even=(bp[inds].astype(float)+bm[inds].astype(float))/2
        inp=(up[0].astype(float)-um[0].astype(float))/2
        if source in ref:np.testing.assert_array_equal(ref[source],odd[0])
        else:ref[source]=odd[0]
        result.append(dict(split=split,source=source,gain=g,x=odd[0],y=odd[1],input=inp,
                           event_ticks=[i+1 for i in inds],odd_norm=np.linalg.norm(odd,axis=1).tolist(),even_norm=np.linalg.norm(even,axis=1).tolist()))
    return result,dict(physical_ticks=ticks,zero_event_ticks=silents,projection_max_error=projerr,pairs=len(groups),admitted=len(result),refused=refused)

def weights(g):
    i=min(1,max(0,int(np.searchsorted(ANCHORS,g,side='right')-1)));a=(g-ANCHORS[i])/(ANCHORS[i+1]-ANCHORS[i])
    return i,a

class Direct:
    def __init__(self,x,y,l):
        self.center=x.mean(0);self.x=x-self.center;self.scale=max(float(np.mean(np.sum(self.x**2,axis=1))),1e-12)
        gram=self.x@self.x.T/self.scale;self.mean=y.mean(1)
        self.dual=np.stack([np.linalg.solve(gram+l*np.eye(len(x)),v-v.mean(0)) for v in y])
    def read(self,x,g):
        t=(x-self.center)@self.x.T/self.scale
        table=self.mean+np.einsum('n,gnw->gw',t,self.dual)
        i,a=weights(g);return (1-a)*table[i]+a*table[i+1]

def evaluate(rows):
    by={p:[r for r in rows if r['split']==p] for p in SPLITS}
    if list(map(len,by.values()))!=[36,24,8,8]:return dict(status='phase_refused',counts={k:len(v) for k,v in by.items()})
    fit=by['fit'];names=list(dict.fromkeys(r['source'] for r in fit))
    table={(r['source'],r['gain']):r for r in fit}
    x=np.stack([table[s,.35]['x'] for s in names]);u=np.stack([table[s,.35]['input'] for s in names])
    y=np.stack([np.stack([table[s,g]['y'] for s in names]) for g in ANCHORS])
    def loss(model,part,field):
        e=[float(np.mean((model(r[field],r['gain'])-r['y'])**2)) for r in by[part]]
        return dict(mse=float(np.mean(e)),case_mse=e)
    models={};results={}
    for m in MODES+('direct_input',):
        if m=='nearest':continue
        field='input' if m=='direct_input' else 'x'
        opts=[(Direct(u,y,l) if m=='direct_input' else Response(x,y,m,l)).read for l in LAMBDAS]
        scores=[loss(o,'val',field)['mse'] for o in opts];idx=int(np.argmin(scores));models[m]=(opts[idx],field)
        results[m]=dict(ridge=LAMBDAS[idx],val_grid=scores)
    models['nearest']=(Response(x,y,'nearest',results['candidate']['ridge']).read,'x')
    models['fixed_gain']=(lambda q,g:q*g/.2,'x')
    beta=np.sum(y*x[None],axis=(1,2))/max(float(np.sum(x*x)),1e-30)
    models['fit_scalar']=(lambda q,g:q*np.interp(g,ANCHORS,beta),'x')
    for m,(f,field) in models.items():
        results.setdefault(m,{})
        for part in ('val','gaincal','held'):results[m][part]=loss(f,part,field)
    gate=all(results['candidate']['gaincal']['mse']<v['gaincal']['mse'] and results['candidate']['held']['mse']<v['held']['mse'] for m,v in results.items() if m!='candidate')
    return dict(status='diagnostic',gate=gate,fit_rank=int(np.linalg.matrix_rank(x-x.mean(0))),fit_unique=len({v.tobytes() for v in x}),scalar_beta=beta.tolist(),results=results,
                odd_even_ratio=[float(np.mean([r['odd_norm'][i] for r in rows])/max(np.mean([r['even_norm'][i] for r in rows]),1e-30)) for i in (0,1)])

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=[]
    for path in a.paths:
        d=json.loads(path.read_text());rows,checks=paired(d);out.append(dict(seed=d['capture']['seed'],checks=checks,evaluation=evaluate(rows)))
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
