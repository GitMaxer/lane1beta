"""Independent fresh live-latch stream parity from actual Y411 captures."""
from __future__ import annotations
import argparse,json,hashlib,time,statistics
from pathlib import Path
from ..y412.stream import Compiled,decision_signature
from ..y410.latch import decide

def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--pins',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();pins={x['seed']:x for x in json.loads(a.pins.read_text())};cases=[];actual_ticks=0
 for path in a.paths:
    raw=path.read_bytes();pin=pins[int(path.stem)];assert len(raw)==pin['local_raw_bytes'] and hashlib.sha256(raw).hexdigest()==pin['local_raw_sha256'];c=json.loads(raw)['capture'];actual_ticks+=c['physical_ticks'];arm=c['arms']['factor'];p0={(r['source'],r['mode']):r['rows'] for r in arm['prototypes']};s=arm['probe_subjects'];plans={m:Compiled({k:p0[k,m] for k in s}) for m in ('keyed','cal_keyed')}
    for name in ('read','early','stale'):
        for r in arm[name]:cases.append((name,c['manifest']['seed'],r,plans['cal_keyed' if r['mode'].startswith('cal_') else 'keyed']))
 times=[]
 for repeat in range(3):
    start=time.perf_counter();old=[[decide(r['rows'][:i+1],c.plan) for i in range(len(r['rows']))] for name,seed,r,c in cases];reference=time.perf_counter()-start
    start=time.perf_counter();new=[];streams=[]
    for name,seed,r,c in cases:
        stream=c.new();new.append([stream.push(z) for z in r['rows']]);streams.append(stream)
    fast=time.perf_counter()-start;count=0;err=0.
    for (name,seed,r,c),lhs,rhs in zip(cases,old,new,strict=True):
        for u,v in zip(lhs,rhs,strict=True):
            assert decision_signature(u)==decision_signature(v);count+=1
            for x,y in zip(u['history'],v['history'],strict=True):err=max(err,max((abs(i-j) for i,j in zip(x['margins'],y['margins'],strict=True)),default=0.))
        if name in ('early','stale'):
            index=len(rhs)-1-int(name=='stale');expected=rhs[index] if index>=0 else None
            assert decision_signature(expected)==decision_signature(r['decision']) if expected is not None else r['decision'] is None
            if r['stop'] is not None:assert expected['winner']==r['stop']['candidate'] and expected['tick']==r['stop']['observed_tick']
    times.append(dict(reference_seconds=reference,stream_seconds=fast,ratio=reference/fast,exact_prefix_decisions=count,max_margin_error=err,fallbacks=sum(x.fallbacks for x in streams),scores=sum(x.decisions for x in streams)))
 a.out.write_text(json.dumps(dict(cases=len(cases),owners=len(a.paths),referenced_native_ticks=actual_ticks,new_physical_ticks=0,repeats=times,median_ratio=statistics.median(v['ratio'] for v in times),scope='fresh actual archived prefixes; stream not activated in native live experiment'),sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
