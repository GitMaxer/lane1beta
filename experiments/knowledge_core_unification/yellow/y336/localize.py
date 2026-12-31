"""Exploratory same-physical-state held pairing, not chronological training qualification."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y295.native import unpack
from ..y313.audit import cos
def analyze(doc):
    c=doc['capture'];result={}
    for arm,ac in c['arms'].items():
        r=ac['read'];out={}
        for lane in ('mesh','spikes','gap','basal'):
            def f(x):
                if x['first'] is None:return None
                z=x['rows'][x['first']]
                if lane=='mesh':return unpack(z['raw']).astype(float)
                if lane=='gap':return (unpack(z['lanes']['voltage']).astype(float)-unpack(z['lanes']['threshold']).astype(float)).reshape(-1)
                return unpack(z['lanes'][lane]).reshape(-1).astype(float)
            proto={v['source']:f(v) for i,v in enumerate(r) if i%2==0}
            def score(v):
                q=f(v)
                if q is None or any(x is None for x in proto.values()):return None
                rank=[(cos(q,x),k) for k,x in proto.items()]
                if any(c is None for c,_ in rank):return None
                rank.sort(reverse=True)
                return None if rank[0][0]-rank[1][0]<=1e-10 else rank[0][1]
            rr=[v for i,v in enumerate(r) if i%2==1];pred=[score(v) for v in rr];sx=[score(v) for v in ac['swap']]
            out[lane]=dict(matches=sum(a==v['source'] for a,v in zip(pred,rr)),refusals=pred.count(None),unique=len({f(v).tobytes() for v in r if f(v) is not None}),swap_expected=sum(a==v['address_source'] for a,v in zip(sx,ac['swap'])),swap_lexical=sum(a==v['source'] for a,v in zip(sx,ac['swap'])))
        result[arm]=out
    return dict(seed=c['manifest']['seed'],new_physical_ticks=0,scope='exploratory same-state held template0 prototype vs template1 and swaps; not independent chronological learning',scores=result)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[analyze(json.loads(x.read_text())) for x in a.paths];print([(v['seed'],v['scores']['address']) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
