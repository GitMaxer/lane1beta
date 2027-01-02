"""Synthetic scale around actual captured native anchor sets, timing not native."""
import argparse,json,random,time,statistics
from pathlib import Path
from frontier import FactorFrontier
from conditional import rank
from noise import flip
def test(doc,n,groups,seed):
    g=random.Random(seed);base=doc['result']['owners'];m={}
    source_codes=[flip(g.choice(base)['source_code'],g.randrange(2,17),g) for _ in range(groups)]
    for i in range(n):
        ref=g.choice(base);m[i]=dict(source_code=source_codes[i%groups],history_codes=[flip(x,g.randrange(2,17),g) for x in ref['history_codes']])
    F=FactorFrontier(m);q=[m[g.randrange(n)] for _ in range(12)];rows=[]
    for w in (.15,.6,1.05):
        for j,r in enumerate(q):
            # small independent exact bit perturbations
            s=flip(r['source_code'],4,g);h=[flip(x,4,g) for x in r['history_codes']];times={}
            for arm in ('flat','factor') if j%2==0 else ('factor','flat'):
                t=time.perf_counter()
                if arm=='flat':flat=rank(m,s,h,w)
                else:got=F.search(s,h,w)
                times[arm]=(time.perf_counter()-t)*1000
            assert flat==got['ranked']
            rows.append(dict(weight=w,times_ms=times,source_xor=got['source_xor'],context_xor=got['context_xor'],visited=got['owners_visited']))
    return dict(n=n,groups=groups,seed=seed,distinct=len(F.groups),rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    doc=json.loads(a.source.read_text());runs=[test(doc,50000,n,171+i) for i,n in enumerate((1000,25000,50000))]
    a.out.write_text(json.dumps(dict(source=a.source.name,runs=runs),indent=2)+'\n')
