"""Audit decoder-gated zeros versus actual recurrent Mesh population; no native hooks."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y268.audit import decode
from ..y279.identify import collect,Model
from ..y270.identify import LAMBDAS

def visibility(d):
    c=d['capture'];W=decode(c['encoder']).astype(float);rows=c['rows'];n=0;zonal_empty=0;recurrent_nonzero=0;raw_zero=0;maxnorm=0;actual=0
    references={}
    for r in rows:
        a=decode(r['raw']).astype(float);v=decode(r['vectors']);w=np.array(r['winners']);empty=(w==0)
        assert np.all(v[empty]==0);norm=np.linalg.norm(a,axis=1);nz=norm>0
        n+=len(w);zonal_empty+=int(empty.sum());recurrent_nonzero+=int((empty&nz).sum());raw_zero+=int((~nz).sum())
        if np.any(empty):maxnorm=max(maxnorm,float(np.max(norm[empty])))
        source=(r['source'],r.get('sign',0))
        if source in references:np.testing.assert_array_equal(references[source][0],a[:4])
        else:references[source]=(a[:4],v[:4],w[:4])
    # Never conflate source/sign pairs across owners; report each sign separately.
    stats=[]
    for sign in sorted({s[1] for s in references}):
        rr=[v for k,v in references.items() if k[1]==sign]
        for t in range(4):
            x=np.stack([r[0][t] for r in rr]);y=np.stack([r[1][t] for r in rr]);active=np.array([r[2][t]>0 for r in rr])
            stats.append(dict(sign=sign,tick=t+1,sources=len(rr),zonal=int(active.sum()),raw_nonzero=int(np.count_nonzero(np.linalg.norm(x,axis=1))),
                              raw_unique=len({v.tobytes() for v in x}),gated_unique=len({v.tobytes() for v in y}),raw_centered_rank=int(np.linalg.matrix_rank(x-x.mean(0)))))
    return dict(seed=c['seed'],ticks=n,zonal_empty=zonal_empty,recurrent_nonzero_at_gate_empty=recurrent_nonzero,raw_zero=raw_zero,empty_max_raw_norm=maxnorm,reference=stats)

def predict_recurrent(d):
    c=d['capture'];W=decode(c['encoder']).astype(float);rows,_=collect(d)
    source={(r['split'],r['source'],r['gain']):r.copy() for r in rows}
    pairs={}
    for r in c['rows']:pairs.setdefault((r['split'],r['source'],r['gains'][1]),{})[r['sign']]=r
    for k,p in pairs.items():
        a,b=p[-1],p[1];r=source[k];i=r['events'][2]-2 # zero-based immediately preceding second target event
        assert a['winners'][i]==b['winners'][i]==0
        raw=(decode(b['raw'])[i].astype(float)-decode(a['raw'])[i].astype(float))/2
        # Observed later raw population, not a new factual source event.
        r['recurrent']=raw@W
    out={}
    for mode in ('last_zonal','later_recurrent'):
        by={p:[] for p in ('fit','val','gaincal','held')}
        for r in source.values():by[r['split']].append({**r,'z1':r['z1'] if mode=='last_zonal' else r['recurrent']})
        def score(m,k):return float(np.mean([np.mean((m.read(x)-x['z2'])**2) for x in by[k]]))
        opts=[Model(by['fit'],'last',l) for l in LAMBDAS];grid=[score(m,'val') for m in opts];i=int(np.argmin(grid));m=opts[i]
        out[mode]=dict(ridge=LAMBDAS[i],val_grid=grid,gaincal=score(m,'gaincal'),held=score(m,'held'))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[]
    for path in a.paths:
        d=json.loads(path.read_text());r=visibility(d)
        if d['capture']['seed'] in (21701,21703,21707):r['conditional_next_event']=predict_recurrent(d)
        res.append(r)
    a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for r in res:print(r['seed'],r['ticks'],r['zonal_empty'],r['recurrent_nonzero_at_gate_empty'],[(v['sign'],v['tick'],v['raw_unique'],v['gated_unique']) for v in r['reference']],r.get('conditional_next_event'))
if __name__=='__main__':main()
