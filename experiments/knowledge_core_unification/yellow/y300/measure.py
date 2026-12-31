"""Observed-state source/gain-disjoint low-rank chart interpolation diagnosis."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y268.audit import decode
from ..y280.receipts import paired
from ..y297.chart import directions
from .grassmann import geodesic,chordal,angles
ANCHORS=np.array([.35,.55,.75])
MODES=('geodesic','chordal','nearest','pooled2','pooled4','union4','linear_naive')

def run(d):
    rows,checks=paired(d);c=d['capture'];seed=c['seed'];assert not checks['refused']
    W=decode(c['encoder']).astype(float);pairs={}
    for r in c['rows']:pairs.setdefault((r['split'],r['source'],r['gains'][1]),{})[r['sign']]=r
    for v in rows:
        a,b=pairs[v['split'],v['source'],v['gain']][-1],pairs[v['split'],v['source'],v['gain']][1]
        idx=np.array(v['event_ticks'])-1
        v['raw']=(decode(b['raw'])[idx].astype(float)-decode(a['raw'])[idx].astype(float))/2
    fit=[r for r in rows if r['split']=='fit'];names=list(dict.fromkeys(r['source'] for r in fit));base=[r for r in fit if r['source'] in names[:4]];new=[r for r in fit if r['source'] in names[4:]]
    U=directions(np.vstack([r['raw'][:3] for r in base]),2);all4=np.vstack([r['raw'][3:] for r in new]);P2=directions(all4,2,U);P4=directions(all4,4,U)
    Q=[directions(np.vstack([r['raw'][3:] for r in new if r['gain']==g]),2,U) for g in ANCHORS]
    ang=[angles(Q[i],Q[i+1]).tolist() for i in range(2)]
    def basis(g,mode):
        if not ANCHORS[0]<=g<=ANCHORS[-1]:raise ValueError('gain outside')
        i=min(1,max(0,int(np.searchsorted(ANCHORS,g,side='right')-1)));w=(g-ANCHORS[i])/(ANCHORS[i+1]-ANCHORS[i]);a,b=Q[i],Q[i+1]
        if mode=='geodesic':return geodesic(a,b,w)
        if mode=='chordal':return chordal(a,b,w)
        if mode=='nearest':return a if w<=.5 else b
        if mode=='pooled2':return P2
        if mode=='pooled4':return P4
        if mode=='union4':
            X=np.column_stack([a,b]);V,s,_=np.linalg.svd(X,full_matrices=False);return V[:,s>s[0]*1e-8]
        if mode=='linear_naive':
            V,s,_=np.linalg.svd((1-w)*a+w*b,full_matrices=False);return V[:,s>s[0]*1e-8]
        raise ValueError(mode)
    res={};refusals={}
    for part in ('val','gaincal','held'):
        rr=[r for r in rows if r['split']==part];res[part]={};refusals[part]={}
        for mode in MODES:
            e=[];norm=[];pr=[];bad=0;dims=[]
            for r in rr:
                x=r['raw'][3];base=(x@U)@U.T;z=x-base
                try:q=basis(r['gain'],mode)
                except ValueError:bad+=1;continue
                np.testing.assert_allclose(U.T@q,0.,atol=1e-8,rtol=0.);y=base+(z@q)@q.T;r0=x-y
                e.append(np.sum(r0*r0));norm.append(np.sum(x*x));pr.append(np.mean((r0@W)**2));dims.append(q.shape[1])
            refusals[part][mode]=bad
            if bad:res[part][mode]=None
            else:res[part][mode]=dict(raw_fraction=float(sum(e)/sum(norm)),projected_mse=float(np.mean(pr)),max_rank=max(dims))
    gate=all(v['geodesic'] is not None and all(q is not None and v['geodesic']['raw_fraction']<q['raw_fraction'] for m,q in v.items() if m not in ('geodesic','pooled4','union4')) for k,v in res.items() if k in ('gaincal','held'))
    return dict(seed=seed,checks=checks,principal_angles=ang,results=res,refusals=refusals,strict_equal_rank_gate=gate)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(v.read_text())) for v in a.paths];a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for r in res:print(r['seed'],r['strict_equal_rank_gate'],r['principal_angles'],{p:{m:v and v['raw_fraction'] for m,v in r['results'][p].items()} for p in ('gaincal','held')})
if __name__=='__main__':main()
