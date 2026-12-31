"""Target-free, disjoint source translation of actual captured physical feature drift."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from ..y295.native import unpack,ARMS,QUERIES
from ..y250.readout import metrics
from .geometry import anchors

def feature(row):
    x=unpack(row['raw'])
    n=np.asarray(row['winners'])
    if x.shape != (4,128) or n.shape != (4,) or any(n<0) or any(n>128):
        raise ValueError('invalid physical trajectory')
    first=np.flatnonzero(n>0)
    if not len(first) or int(first[0])!=row['first']:
        raise ValueError('missing or inconsistent physical event')
    return x[first[0]].astype(float)

def drift_rows(c,rows):
    groups=c['manifest']['groups']
    expected=[(s,j,template.format(s)) for k in ('old','new') for s in groups[k] for j,template in enumerate(QUERIES)]
    if [(r['source'],r['query_index'],r['cue']) for r in rows]!=expected:
        raise ValueError('source/template ordering')
    ref={(r['source'],r['query_index']):r for r in c['initial']}
    result={}
    for r in rows:
        key=(r['source'],r['query_index']);a=ref[key]
        if (r['ids'],r['input'],r['pins'])!=(a['ids'],a['input'],a['pins']):
            raise ValueError('source input mismatch')
        result[key]=np.stack([feature(a),feature(r)])
    return result

def evaluate(c,rows,names,disjoint,old=None):
    if set(names)&set(disjoint) or len(names)!=4 or len(disjoint)!=4:
        raise ValueError('anchor/evaluation source overlap')
    d=anchors(rows,disjoint)
    r=np.stack([rows[s,j] for s in names for j in (1,2)])
    x,z=r[:,0],r[:,1];e=z-x
    B=unpack(c['decoder']['B']);bias=unpack(c['decoder']['b'])
    truth=np.stack([c['manifest']['truth'][s]['target'] for s in names for _ in (1,2)])
    base=metrics(truth,x@B+bias)
    results={}
    for k,out in [('natural',z),('translate',z-d),('reverse',z+d)]+([] if old is None else [('stale',z-anchors(old,disjoint))]):
        result=metrics(truth,out@B+bias)
        result['drift_energy']=float(np.mean(np.sum((out-x)**2,axis=1)))
        results[k]=result
    cross=float(2*np.mean((e-d)@d));norm=float(d@d);rem=results['translate']['drift_energy'];raw=results['natural']['drift_energy']
    if not np.isclose(raw,norm+rem+cross,rtol=1e-12,atol=1e-12):
        raise ValueError('drift decomposition mismatch')
    b=results['translate'];a=results['natural']
    gate=b['drift_energy']<=.25*a['drift_energy'] and b['mse']<=base['mse']+.01 and b['mse']<=.75*a['mse']
    return dict(anchor_sources=disjoint,evaluated_sources=names,initial=base,controls=results,anchor_shift_energy=norm,cross_term=cross,geometric_delta=1.-rem/raw if raw else None,gate=bool(gate),anchor_vector=d.tolist())

def measure(d):
    c=d['capture'];m=c['manifest'];groups=m['groups']
    if c['status']!='complete' or not c['rollback_exact'] or m['seed'] not in (22101,22103,22107):
        raise ValueError('primary cohort ineligible')
    results={}
    for arm in ARMS:
        a=drift_rows(c,c['arms'][arm]['old']['read']);b=drift_rows(c,c['arms'][arm]['new']['read'])
        results[arm]={}
        for phase,rows in [('old',a),('new',b)]:
            results[arm][phase]={}
            for k,other in [('old','new'),('new','old')]:
                results[arm][phase][k]=evaluate(c,rows,groups[k],groups[other],a if phase=='new' else None)
    return dict(seed=m['seed'],scope='read-copy diagnostic only',physical_ticks_added=0,source=m['owner'],groups=groups,results=results,qualified=all(results[a]['new'][k]['gate'] for a in ARMS for k in ('old','new')))

def main():
    p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=measure(json.loads(a.capture.read_text()));print(res['seed'],res['qualified'],[(arm,[(k,round(v['geometric_delta'],4),round(v['controls']['translate']['mse'],6),v['gate']) for k,v in x['new'].items()]) for arm,x in res['results'].items()])
    a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
