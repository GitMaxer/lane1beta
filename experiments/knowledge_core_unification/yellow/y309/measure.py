"""Cue-only source observability from the existing Y295 actual physical receipts."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y295.native import unpack,ARMS

def feature(r,kind):
    if kind=='input':return unpack(r['input']).astype(float)
    if r['first'] is None:return None
    return unpack(r['raw'])[r['first']].astype(float)

def stats(rr,kind,groups):
    xs={};m=0
    for r in rr:
        assert not r['bound'];x=feature(r,kind)
        if x is None:m+=1
        else:xs[(r['source'],r['query_index'])]=x
    names=groups['old']+groups['new'];assert len(rr)==len(names)*3
    same=[];different=[];collisions=0;matches=0;held_refused=0;by={}
    def cos(a,b):
        n=float(np.linalg.norm(a)*np.linalg.norm(b));return float(a@b/n) if n>1e-20 else None
    for s in names:
        for i,j in ((0,1),(0,2),(1,2)):
            if (s,i) in xs and (s,j) in xs:
                a,b=xs[s,i],xs[s,j];v=cos(a,b)
                if v is not None:same.append(v)
        for t in names:
            if s>=t:continue
            for i in range(3):
                if (s,i) in xs and (t,i) in xs:
                    a,b=xs[s,i],xs[t,i];collisions+=int(np.array_equal(a,b));v=cos(a,b)
                    if v is not None:different.append(v)
        for j in (1,2):
            x=xs.get((s,j));scores=[]
            if x is not None:
                for t in names:
                    if (t,0) in xs:
                        z=cos(x,xs[t,0])
                        if z is not None:scores.append((z,t))
            scores.sort(reverse=True)
            if len(scores)!=len(names) or abs(scores[0][0]-scores[1][0])<1e-10:
                held_refused+=1;out=None
            else:out=scores[0][1];matches+=int(out==s)
            by[s,j]=dict(source=s,held_query=j,predicted_source=out)
    return dict(observed_queries=len(xs),missing_queries=m,same_source_paraphrase_cosine=float(np.mean(same)) if same else None,same_template_cross_source_cosine=float(np.mean(different)) if different else None,cross_source_exact_collisions=collisions,held_source_matches=matches,held_source_refused=held_refused,held_total=16,decisions=list(by.values()))
def run(d):
    c=d['capture'];seed=c['manifest']['seed']
    if c['status']!='complete':return dict(seed=seed,status=c['status'],no_live_update=True)
    groups=c['manifest']['groups'];res=dict(initial={k:stats(c['initial'],k,groups) for k in ('input','mesh')},arms={})
    for arm in ARMS:
        res['arms'][arm]={}
        for phase in ('old','new'):
            rr=c['arms'][arm][phase]['read'];v={k:stats(rr,k,groups) for k in ('input','mesh')}
            # Sensory code fixed bitwise across arms/checkpoints even if learning changes native activity.
            assert v['input']==res['initial']['input'];res['arms'][arm][phase]=v['mesh']
    return dict(seed=seed,status='diagnostic',results=res,no_live_update=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(f.read_text())) for f in a.paths];a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for r in res:print(r['seed'],[(k,v['held_source_matches'],v['held_source_refused'],v['cross_source_exact_collisions']) for k,v in r.get('results',{}).get('initial',{}).items()],[(a,p,v['held_source_matches']) for a,ph in r.get('results',{}).get('arms',{}).items() for p,v in ph.items()])
if __name__=='__main__':main()
