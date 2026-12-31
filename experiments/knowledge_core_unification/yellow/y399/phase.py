"""Read-only per-tick physical identity audit of the frozen Y398 cohort.
No armed runtime, no fitted held labels, no missing-event denominator reduction.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from ..y381.receipt import unpack

LANES=('mesh_current','mesh_recurrent','mesh_all','afferent','spikes','source_tags')
MODES=('stock','keyed','shuffled','zero','cal_keyed','cal_sham','cal_wrong','cal_zero')

def unit(x):
    x=np.asarray(x,dtype=np.float64).reshape(-1)
    if not np.isfinite(x).all():raise ValueError('nonfinite frame')
    norm=np.linalg.norm(x)
    return None if norm<=1e-12 else x/norm

def vector(row,lane):
    raw=unpack(row['raw']);src=unpack(row['sources'])
    if raw.shape!=(128,) or src.shape!=raw.shape or not np.isin(src,(-2,-1,0,1)).all():raise ValueError('source shape or domain')
    if not np.array_equal(raw==0,src==-1) or int((src>=0).sum())!=row['current_events']:raise ValueError('physical source receipt')
    if lane=='mesh_current':return raw*(src>=0)
    if lane=='mesh_recurrent':return raw*(src==-2)
    if lane=='mesh_all':return raw
    if lane=='afferent':return unpack(row['afferent'])
    if lane=='spikes':return unpack(row['lanes']['spikes'])
    if lane=='source_tags':return np.stack((src==0,src==1,src==-2))
    raise ValueError('unknown lane')

def winner(query,prototypes):
    q=unit(query)
    if q is None:return None
    ranked=[]
    for key,v in prototypes.items():
        p=unit(v)
        if p is not None:ranked.append((float(q@p),key))
    ranked.sort(reverse=True)
    return ranked[0][1] if len(ranked)>=2 and ranked[0][0]-ranked[1][0]>1e-12 else None

def evaluate(c):
    a=c['arms']['factor'];subjects=a['probe_subjects'];n=len(subjects)
    if len(set(subjects))!=n or n!=4:raise ValueError('source cohort')
    def index(rows):
        res={}
        for r in rows:
            k=r['source'],r['mode']
            if k in res or len(r['rows'])!=8:raise ValueError('duplicate or length')
            if any(b['tick']!=a['tick']+1 for a,b in zip(r['rows'],r['rows'][1:])):raise ValueError('clock')
            res[k]=r
        if set(res)!={(s,m) for s in subjects for m in MODES}:raise ValueError('incomplete attempts')
        return res
    p=index(a['prototypes']);h=index(a['read']);out={}
    for m in MODES:
        fam='cal_keyed' if m.startswith('cal_') else 'keyed'
        d={}
        for lane in LANES:
            pv={s:[vector(r,lane) for r in p[s,fam]['rows']] for s in subjects}
            hv={s:[vector(r,lane) for r in h[s,m]['rows']] for s in subjects}
            ticks=[];prefix=[]
            for i in range(8):
                for dest,select in ((ticks,lambda v:v[i]),(prefix,lambda v:np.stack(v[:i+1]))):
                    proto={s:select(v) for s,v in pv.items()};results={s:winner(select(v),proto) for s,v in hv.items()}
                    dest.append(dict(correct=sum(v==s for s,v in results.items()),abstained=sum(v is None for v in results.values()),attempts=n,by_source=results))
            d[lane]=dict(tick=ticks,prefix=prefix)
        out[m]=dict(lanes=d,spikes=[sum(int(unpack(h[s,m]['rows'][i]['lanes']['spikes']).sum()) for s in subjects) for i in range(8)],current_events=[sum(h[s,m]['rows'][i]['current_events'] for s in subjects) for i in range(8)],source_tags=[{str(tag):sum(int((unpack(h[s,m]['rows'][i]['sources'])==tag).sum()) for s in subjects) for tag in (-2,-1,0,1)} for i in range(8)])
    return dict(seed=c['manifest']['seed'],attempts=n,scope='read-only archived physical frames; fixed prototype classifier; no intervention',modes=out)

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);args=p.parse_args()
    r=[evaluate(json.loads(x.read_text())['capture']) for x in args.paths]
    args.out.write_text(json.dumps(r,sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
