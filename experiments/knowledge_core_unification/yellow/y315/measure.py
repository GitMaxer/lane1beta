"""Fixed current-event-aligned temporal geometry on already observed trajectories."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y295.native import unpack,ARMS,QUERIES

MODES=('raw','difference','initial_difference')
def vectors(row):
    z=unpack(row['raw']).astype(float);n=np.asarray(row['winners'])
    if z.shape!=(4,128) or n.shape!=(4,) or any(n<0) or any(n>128) or not np.isfinite(z).all():raise ValueError('bad physical trace')
    hit=np.flatnonzero(n>0)
    if not len(hit):
        if row['first'] is not None:raise ValueError('inconsistent event')
        return dict.fromkeys(MODES)
    t=int(hit[0])
    if t!=row['first']:raise ValueError('inconsistent event')
    return dict(raw=z[t],difference=z[t]-z[t-1] if t>0 else None,initial_difference=z[t]-z[0] if t>0 else None)
def nearest(x,protos):
    if x is None or any(v is None for v in protos.values()):return None
    n=float(np.linalg.norm(x))
    if n<=1e-20:return None
    scores=[]
    for s,y in protos.items():
        d=n*float(np.linalg.norm(y))
        if d<=1e-20:return None
        scores.append((float(x@y/d),s))
    scores.sort(reverse=True)
    return scores[0][1] if scores[0][0]-scores[1][0]>1e-10 else None
def records(rows,expected):
    if [(r['source'],r['query_index'],r['cue']) for r in rows]!=expected:raise ValueError('source/template ordering')
    return {(r['source'],r['query_index']):vectors(r) for r in rows}
def score(rows,protos,names,mode):
    p={s:protos[s,0][mode] for s in names}
    decisions=[]
    for s in names:
        for j in (1,2):
            prediction=nearest(rows[s,j][mode],p)
            decisions.append(dict(source=s,query_index=j,predicted=prediction))
    return dict(matches=sum(v['source']==v['predicted'] for v in decisions),refused=sum(v['predicted'] is None for v in decisions),decisions=decisions)
def evaluate(d):
    c=d['capture'];m=c['manifest']
    if c['status']!='complete' or not c['rollback_exact'] or m['seed'] not in (22101,22103,22107):raise ValueError('primary cohort ineligible')
    names=m['groups']['old']+m['groups']['new'];expected=[(s,j,template.format(s)) for s in names for j,template in enumerate(QUERIES)]
    init=records(c['initial'],expected);initial={mode:score(init,init,names,mode) for mode in MODES}
    data={};missing=0
    for arm in ARMS:
        data[arm]={}
        for phase in ('old','new'):
            rr=c['arms'][arm][phase]['read'];x=records(rr,expected)
            missing+=sum(v['raw'] is None for v in x.values())
            data[arm][phase]={}
            for mode in MODES:
                data[arm][phase][mode]=dict(transfer=score(x,init,names,mode),within=score(x,x,names,mode))
    gates={mode:missing==0 and initial[mode]['matches']>=initial['raw']['matches'] and all(data[a]['new'][mode]['transfer']['matches']>=12 and data[a]['new'][mode]['transfer']['matches']>data[a]['new']['raw']['transfer']['matches'] for a in ARMS) for mode in MODES[1:]}
    return dict(seed=m['seed'],scope='detached, observed physical geometry; no factual values, learning or extra native ticks',physical_ticks_added=0,source=m['owner'],missing_events=missing,initial=initial,arms=data,gates=gates)
def main():
    p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=evaluate(json.loads(a.capture.read_text()));print(res['seed'],res['gates'],[(a,[(k,v['transfer']['matches'],v['within']['matches']) for k,v in x['new'].items()]) for a,x in res['arms'].items()])
    a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
