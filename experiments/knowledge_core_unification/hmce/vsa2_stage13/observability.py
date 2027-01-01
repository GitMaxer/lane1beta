"""Exploratory *observer-only* common-mode contrast, no organism edits.
Pre-specified after the first seed's D probes, before its held panel finished.
Fit on eight native fit episodes, thresholds on CalA, view selection on CalB.
No returned prediction is an HKB fact or an organism-generated word.
"""
import argparse,json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

NAMES=('time','role','causal','epistemic')
CLASSES=(3,3,2,3)
VIEWS=('raw_branch','branch_contrast','temporal_contrast','soma_prediction','soma_residual','mesh','spikes')

def target(group):
    g,*ids=group.split(':')
    if g in ('factor10','factor11','syn10'):
        t=tuple(map(int,ids));assert len(t)==4 and all(0<=j<n for j,n in zip(t,CLASSES,strict=True));return t
    assert g.endswith('_unknown'),group
    return (-1,)*4

def features(es,zone_order='canonical'):
    assert len(es)==4 and zone_order in ('canonical','native')
    rows=[e['dend'] for e in es]
    assert all(len(rr)==2 and {d['zone'] for d in rr}=={0,1} for rr in rows)
    if zone_order=='canonical':rows=[sorted(rr,key=lambda d:d['zone']) for rr in rows]
    b=np.asarray([[d['branch'] for d in rr] for rr in rows],float)
    p=np.asarray([[d['prediction'] for d in rr] for rr in rows],float)
    contrast=b-b.mean(-1,keepdims=True)
    vals=(b[1:],contrast[1:],contrast[1:]-contrast[:1],p[1:],p[1:]-p[:1],*[np.asarray([e[k] for e in es[1:]],float) for k in ('mesh','spikes')])
    return {k:v.ravel() for k,v in zip(VIEWS,vals,strict=True)}

def fit(rows,labels):
    a=np.stack(rows);m=a.mean(0);a=a-m;s=max(float(np.linalg.norm(a,axis=1).mean()),1e-8);a/=s
    gram=a@a.T+.5*np.eye(len(a));y=np.array(labels)
    return m,s,a,[np.linalg.solve(gram,np.eye(n)[y[:,i]]) for i,n in enumerate(CLASSES)]

def predict(model,x):
    m,s,a,co=model;q=a@((x-m)/s);out=[]
    for c in co:
        z=q@c;j=int(np.argmax(z));out.append((j,float(z[j]),float(z[j]-np.max(np.delete(z,j)))))
    return out

def thresholds(preds,ys):
    res=[]
    for f in range(4):
        data=[(p[f],y[f]) for p,y in zip(preds,ys,strict=True)];good=[z for z,y in data if z[0]==y and z[2]>1e-6];best=None
        for s in {z[1] for z in good}:
            for m in {z[2] for z in good}:
                accept=[z[1]>=s-1e-12 and z[2]>=max(1e-6,m-1e-12) for z,y in data]
                if any(a and z[0]!=y for a,(z,y) in zip(accept,data)):continue
                value=(sum(accept),m,s)
                if best is None or value>best:best=value
        res.append(None if best is None else (best[2]-1e-12,max(1e-6,best[1]-1e-12)))
    return res

def admit(pred,th):
    return [z[0] if t is not None and z[1]>=t[0] and z[2]>=t[1] else -1 for z,t in zip(pred,th,strict=True)]

def category(p,y):return 'correct' if y>=0 and p==y else 'refused' if p<0 else 'wrong' if y>=0 else 'unknown_admit'

def score(rows):
    ct=Counter();factors={k:Counter() for k in NAMES}
    for p,y in rows:
        cats=[category(a,b) for a,b in zip(p,y,strict=True)];ct.update(cats);ct['complete_correct']+=all(c=='correct' for c in cats)
        for k,c in zip(NAMES,cats):factors[k][c]+=1
    return dict(counts=dict(ct),factor={k:dict(v) for k,v in factors.items()},exposures=len(rows))

def run(raw,completed,zone_order="canonical"):
    data=defaultdict(list)
    for line in raw.open():
        r=json.loads(line);arm=r['arm'];s=r['seed']
        if r['track']!='native' or s not in completed:continue
        if arm in ('comp:fit','comp:threshold_cal','comp_cal:stock','comp_held:stock','text_held:stock','comp_held:geometry'):
            data[s,arm].append((features(r['events'],zone_order),target(r['group'])))
    result=[]
    for s in completed:
        a,ya=zip(*data[s,'comp:fit']);b,yb=zip(*data[s,'comp:threshold_cal']);c,yc=zip(*data[s,'comp_cal:stock']);assert len(a)==len(b)==len(c)==8
        models={k:fit([v[k] for v in a],ya) for k in VIEWS}
        th={k:thresholds([predict(models[k],v[k]) for v in b],yb) for k in VIEWS}
        def decode(v):return {k:admit(predict(models[k],v[k]),th[k]) for k in VIEWS}
        cal=[decode(v) for v in c];choice=[];support=[]
        for f in range(4):
            good=[]
            for j,k in enumerate(VIEWS):
                values=[category(v[k][f],y[f]) for v,y in zip(cal,yc)]
                if 'wrong' not in values and 'unknown_admit' not in values and 'correct' in values:good.append((values.count('correct'),-j,k))
            sel=max(good) if good else (0,0,None);choice.append(sel[-1]);support.append(sel[0])
        def panel(rows):
            allviews=defaultdict(list)
            for v,y in rows:
                out=decode(v);out['cal_selected']=[-1 if k is None else out[k][i] for i,k in enumerate(choice)]
                for k,v in out.items():allviews[k].append((v,y))
            return {k:score(v) for k,v in allviews.items()}
        result.append(dict(seed=s,exploratory=True,zone_order=zone_order,cal_selected=choice,cal_support=support,cal=panel(data[s,'comp_cal:stock']),held_reference=panel(data[s,'comp_held:stock']),held_geometry=panel(data[s,'comp_held:geometry']),held_text=panel(data[s,'text_held:stock'])))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--summary',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--zone-order',choices=('canonical','native'),default='canonical');a=p.parse_args();seeds=[r['seed'] for r in json.loads(a.summary.read_text())];a.out.write_text(json.dumps(run(a.raw,seeds,a.zone_order),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
