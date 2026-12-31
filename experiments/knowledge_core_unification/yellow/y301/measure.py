"""Cue-conditioned actual phase charts; reference event is observed, future event is not used for routing."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y268.audit import decode
from ..y280.receipts import paired
from ..y297.chart import directions
from ..y300.grassmann import angles,geodesic,chordal

MODES=('reference_geodesic','reference_nearest','reference_sham','input_geodesic','input_nearest','input_sham','pooled2','pooled4','cue_union4')
def unit(x):
    return x/max(float(np.linalg.norm(x)),1e-12)

def run(d):
    rows,checks=paired(d);c=d['capture'];seed=c['seed'];assert not checks['refused']
    W=decode(c['encoder']).astype(float);pairs={}
    for r in c['rows']:pairs.setdefault((r['split'],r['source'],r['gains'][1]),{})[r['sign']]=r
    for v in rows:
        a,b=pairs[v['split'],v['source'],v['gain']][-1],pairs[v['split'],v['source'],v['gain']][1]
        idx=np.array(v['event_ticks'])-1
        raw_a,raw_b=decode(a['raw']).astype(float),decode(b['raw']).astype(float)
        v['raw']=(raw_b[idx]-raw_a[idx])/2
        # Known input cue or first *reference* event common mode, prior to target windows.
        v['input_cue']=unit(decode(a['cue_vector']).astype(float))
        ref=v['reference_tick']-1;v['reference_cue']=unit((raw_a[ref]+raw_b[ref])/2)
        v['cue']=a['cue']
    fit=[r for r in rows if r['split']=='fit'];names=list(dict.fromkeys(r['source'] for r in fit));base=[r for r in fit if r['source'] in names[:4]];new=[r for r in fit if r['source'] in names[4:]]
    U=directions(np.vstack([r['raw'][:3] for r in base]),2);all4=np.vstack([r['raw'][3:] for r in new]);P2=directions(all4,2,U);P4=directions(all4,4,U)
    cues=list(dict.fromkeys(r['cue'] for r in new));assert len(cues)==2
    Q=[directions(np.vstack([r['raw'][3:] for r in new if r['cue']==v]),2,U) for v in cues]
    joined=np.column_stack(Q);V,s,_=np.linalg.svd(joined,full_matrices=False);union=V[:,s>s[0]*1e-8]
    ang=angles(*Q).tolist()
    anchors={k:np.stack([np.mean([r[k] for r in new if r['cue']==cue],axis=0) for cue in cues]) for k in ('input_cue','reference_cue')}
    def descriptor(r,k):
        a,b=anchors[k];v=b-a;q=r[k];den=float(v@v)
        if den<1e-12:raise ValueError('indistinguishable cue anchors')
        t=float((q-a)@v/den);w=max(0.,min(1.,t));dist=float(np.linalg.norm(q-(a+w*v))/np.sqrt(den))
        return w,t,dist
    def basis(r,mode):
        if mode=='pooled2':return P2
        if mode=='pooled4':return P4
        if mode=='cue_union4':return union
        k='reference_cue' if mode.startswith('reference') else 'input_cue';w,t,dist=descriptor(r,k)
        if mode.endswith('nearest'):return Q[0 if w<=.5 else 1]
        if mode.endswith('sham'):w=1-w
        return geodesic(Q[0],Q[1],w)
    result={};per_cue={};routing={};refusals={}
    for part in ('fit','val','gaincal','held'):
        rr=[r for r in rows if r['split']==part];result[part]={};routing[part]={};per_cue[part]={};refusals[part]={}
        for k in anchors:
            vals=[descriptor(r,k) for r in rr];routing[part][k]=dict(mean_normalized_distance=float(np.mean([v[2] for v in vals])),outside_segment=sum(not 0<=v[1]<=1 for v in vals),min_t=min(v[1] for v in vals),max_t=max(v[1] for v in vals))
        for mode in MODES:
            e=[];norm=[];pr=[];bad=0;dims=[]
            for r in rr:
                x=r['raw'][3];base=(x@U)@U.T;z=x-base
                try:q=basis(r,mode)
                except ValueError:bad+=1;continue
                np.testing.assert_allclose(U.T@q,0.,atol=1e-8,rtol=0.);y=base+(z@q)@q.T;r0=x-y
                e.append(np.sum(r0*r0));norm.append(np.sum(x*x));pr.append(np.mean((r0@W)**2));dims.append(q.shape[1])
            refusals[part][mode]=bad
            if bad:result[part][mode]=None
            else:
                result[part][mode]=dict(raw_fraction=float(sum(e)/sum(norm)),projected_mse=float(np.mean(pr)),max_rank=max(dims))
                per_cue[part][mode]={q:float(sum(v for v,r in zip(e,rr) if r['cue']==q)/max(sum(v for v,r in zip(norm,rr) if r['cue']==q),1e-30)) for q in dict.fromkeys(r['cue'] for r in rr)}
    gate=all(v['reference_geodesic'] is not None and all(q is not None and v['reference_geodesic']['raw_fraction']<q['raw_fraction'] for m,q in v.items() if m not in ('reference_geodesic','pooled4','cue_union4')) for k,v in result.items() if k in ('gaincal','held'))
    return dict(seed=seed,checks=checks,cue_chart_angles=ang,anchor_cues=cues,results=result,per_cue=per_cue,routing=routing,refusals=refusals,strict_equal_rank_gate=gate)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(v.read_text())) for v in a.paths];a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for r in res:print(r['seed'],r['strict_equal_rank_gate'],r['cue_chart_angles'],{p:{m:v and v['raw_fraction'] for m,v in r['results'][p].items()} for p in ('gaincal','held')},r['routing']['held'])
if __name__=='__main__':main()
