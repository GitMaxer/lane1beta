"""Train on disjoint owner/source probes only; validate leave-owner-out.
One compact ridge predictor. Target is optimistic physical reachability, not
native event success or token. Feature-only scoring on fresh owners.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
K=8

def target(r):return float(np.log1p(r['reachable']+4*int(r['opponent_possible'])))
def fit(rows,alpha,time_only=False):
    x=np.asarray([r['features'] for r in rows],float)
    if time_only:x=x[:,:1]
    y=np.asarray([target(r) for r in rows]);mu=x.mean(0);sd=x.std(0);sd=np.where(sd<1e-8,1.,sd);z=np.clip((x-mu)/sd,-6,6);f=np.column_stack([np.ones(len(z)),z,z*z]);pen=np.eye(f.shape[1])*alpha;pen[0,0]=0.;coef=np.linalg.solve(f.T@f+pen,f.T@y)
    return dict(mean=mu.tolist(),std=sd.tolist(),coef=coef.tolist(),alpha=alpha,time_only=time_only)
def scores(model,rows):
    x=np.asarray([r['features'] for r in rows],float)
    if model['time_only']:x=x[:,:1]
    z=np.clip((x-np.asarray(model['mean']))/np.asarray(model['std']),-6,6);f=np.column_stack([np.ones(len(z)),z,z*z]);return f@np.asarray(model['coef'])
def top(score,rows,k=K):return sorted([rows[i]['phase'] for i in sorted(range(len(rows)),key=lambda i:(-float(score[i]),rows[i]['phase']))[:k]])
def qual(rows,phases):
    s=[r for r in rows if r['phase'] in phases];return dict(reachable=sum(r['reachable'] for r in s),opponent=sum(r['opponent_possible'] for r in s),phases=len(s),score=sum(target(r) for r in s))
def train(panels):
    if len({x['seed'] for x in panels})!=len(panels):raise ValueError('duplicate owners')
    stats={}
    for alpha in (.1,1.,10.,100.):
        vals=[]
        for h in panels:
            rows=[r for x in panels if x['seed']!=h['seed'] for r in x['rows']];model=fit(rows,alpha);picked=top(scores(model,h['rows']),h['rows']);vals.append(dict(seed=h['seed'],**qual(h['rows'],picked)))
        stats[alpha]=vals
    alpha=max(stats,key=lambda k:(sum(x['score'] for x in stats[k]),-k));rows=[r for x in panels for r in x['rows']];model=fit(rows,alpha);time=fit(rows,alpha,True)
    return dict(train_seeds=[p['seed'] for p in panels],alpha=alpha,cv=stats,model=model,time_model=time)
def selectors(model,panel,k=K):
    rows=panel['rows'];n=len(rows);rng=np.random.default_rng(panel['seed']+90000)
    return dict(forecast=top(scores(model['model'],rows),rows,k),past=top([r['features'][22] for r in rows],rows,k),time=top(scores(model['time_model'],rows),rows,k),oracle=top([target(r) for r in rows],rows,k),uniform=[rows[i]['phase'] for i in np.linspace(0,n-1,k,dtype=int)],random=[rows[i]['phase'] for i in sorted(rng.choice(n,size=k,replace=False))])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(train([json.loads(x.read_text()) for x in a.paths]),indent=2,allow_nan=False))
