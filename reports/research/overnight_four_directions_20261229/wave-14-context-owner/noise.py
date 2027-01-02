"""Actual admitted source/ordered-code perturbation analysis, detached from physical path."""
from collections import defaultdict,Counter
import argparse,json,random
from pathlib import Path
from conditional import rank
from frontier import FactorFrontier
from packed import WIDTH
DELTAS=(0,4,8,16,32)
SNOISE=(0,8,16,32)
HNOISE=(0,16,32,64)
def flip(code,n,g):return code^sum(1<<i for i in g.sample(range(WIDTH),n))
def band(owners,s,h,delta,k=5):
    dist={i:(v['source_code']^s).bit_count() for i,v in owners.items()};m=min(dist.values())
    eligible=[i for i,v in dist.items() if v<=m+delta]
    r=sorted(((sum((x^y).bit_count() for x,y in zip(owners[i]['history_codes'],h)),dist[i],i) for i in eligible))[:k]
    return [v[2] for v in r],len(eligible)
def evaluate(doc):
    run=doc['result'];seed=run['seed'];owners={x['eid']:x for x in run['owners']};F=FactorFrontier(owners);cases=[]
    # Only unique known source/history owners. Use actual low/high consumed ACh
    # scalar at primary recall, rather than hypothetical assignment.
    m={}
    for r in run['queries']:
        if r['target'] is None or r['variant']!='exact' or r['arm']!='stock':continue
        call=next((x for x in r['calls'] if x['top_k']==5),None)
        if call:m.setdefault(r['target'],{})[r['state']]=call['m']
    for i,ws in m.items():
        w=owners[i]
        if set(ws)!={'natural','low','high'}:continue
        for ns in SNOISE:
            for nh in HNOISE:
                for rep in range(3):
                    g=random.Random(seed*1000000+i*10000+ns*100+nh*5+rep);s=flip(w['source_code'],ns,g);h=[flip(x,nh,g) for x in w['history_codes']]
                    scores={}
                    source=rank(owners,s,h,0);late=rank(owners,s,h,.6,candidates=[v[1] for v in source])
                    ranks={'source':[v[1] for v in source],'late':[v[1] for v in late]}
                    for label,weight in [('fixed',.6),*ws.items()]:
                        expected=rank(owners,s,h,weight);actual=F.search(s,h,weight)
                        assert expected==actual['ranked']
                        ranks[label]=[v[1] for v in expected]
                        scores[label]=dict(source_xor=actual['source_xor'],context_xor=actual['context_xor'],visited=actual['owners_visited'])
                    for delta in DELTAS:
                        v,n=band(owners,s,h,delta);ranks['band'+str(delta)]=v;scores['band'+str(delta)]=dict(visited=n)
                    cases.append(dict(owner=i,source_noise=ns,history_noise=nh,rep=rep,ranks=ranks,cost=scores))
    return dict(seed=seed,nowners=len(owners),cases=cases)
def stats(rows):
    out={}
    for name in rows[0]['ranks']:
        vals=[x['ranks'][name] for x in rows]
        out[name]=dict(top1=sum(bool(v) and v[0]==x['owner'] for x,v in zip(rows,vals)),top5=sum(x['owner'] in v for x,v in zip(rows,vals)),
                       visited=sum(x['cost'].get(name,{}).get('visited',0) for x in rows))
    return dict(n=len(rows),arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    first=evaluate(json.loads(a.paths[0].read_text()))
    cal=first['cases'];s=stats(cal);clean=stats([x for x in cal if x['source_noise']==x['history_noise']==0])
    eligible=[d for d in DELTAS if clean['arms']['band'+str(d)]['top5']==clean['arms']['fixed']['top5']]
    selected=max(eligible,key=lambda d:(s['arms']['band'+str(d)]['top5'],-d))
    # Persist calibration policy before computing heldout summaries.
    calibration=dict(seed=first['seed'],selected_delta=selected,stats=s,clean=clean)
    a.out.with_name('noise_calibration.json').write_text(json.dumps(calibration,indent=2)+'\n')
    runs=[first]+[evaluate(json.loads(p.read_text())) for p in a.paths[1:]]
    results=[]
    for run in runs:
        cases=run['cases'];result=dict(seed=run['seed'],nowners=run['nowners'],all=stats(cases),by_noise={})
        for ns in SNOISE:
            for nh in HNOISE:
                result['by_noise'][str(ns)+','+str(nh)]=stats([x for x in cases if x['source_noise']==ns and x['history_noise']==nh])
        results.append(result)
    a.out.write_text(json.dumps(dict(calibration=calibration,results=results),indent=2)+'\n')
