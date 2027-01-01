from __future__ import annotations
import argparse,json,time,statistics
from pathlib import Path
from .stream import Compiled,decision_signature
from ..y410.latch import decide
from ..y399.phase import MODES

def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();rows=[];cases=[]
 for x in a.paths:
    c=json.loads(x.read_text())['capture'];arm=c['arms']['factor'];p0={(r['source'],r['mode']):r['rows'] for r in arm['prototypes']};s=arm['probe_subjects'];plans={m:Compiled({k:p0[k,m] for k in s}) for m in ('keyed','cal_keyed')};cases.extend((x.parent.name,c['manifest']['seed'],r,plans['cal_keyed' if r['mode'].startswith('cal_') else 'keyed']) for r in arm['read'])
 times=[]
 for repeat in range(3):
    t=time.perf_counter();old=[[decide(r['rows'][:i+1],c.plan) for i in range(8)] for group,seed,r,c in cases];ref=time.perf_counter()-t
    t=time.perf_counter();new=[];streams=[]
    for group,seed,r,c in cases:
        s=c.new();res=[s.push(z) for z in r['rows']];new.append(res);streams.append(s)
    elapsed=time.perf_counter()-t;errors=[];max_margin=0.
    for lhs,rhs in zip(old,new,strict=True):
        for u,v in zip(lhs,rhs,strict=True):
            if decision_signature(u)!=decision_signature(v):errors.append((u,v))
            for x,y in zip(u['history'],v['history'],strict=True):
                assert len(x['margins'])==len(y['margins']);max_margin=max(max_margin,max((abs(i-j) for i,j in zip(x['margins'],y['margins'],strict=True)),default=0.))
    assert not errors
    times.append(dict(reference_seconds=ref,stream_seconds=elapsed,ratio=ref/elapsed,max_margin_error=max_margin,exact_prefix_decisions=len(cases)*8,fallbacks=sum(s.fallbacks for s in streams),scores=sum(s.decisions for s in streams)))
 a.out.write_text(json.dumps(dict(cases=len(cases),repeats=times,median_ratio=statistics.median(v['ratio'] for v in times),scope='detached archive latch repeated-prefix computation; no native runtime acceleration'),sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
