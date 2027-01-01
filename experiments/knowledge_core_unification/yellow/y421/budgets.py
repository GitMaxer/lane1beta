"""Per-query mismatches cannot be hidden by aggregate spike savings."""
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
from ..y381.receipt import unpack

def total(r):return sum(int(unpack(z['lanes']['spikes']).sum()) for z in r['rows'])
def evaluate(raw,name,pin):
 if len(raw)!=pin['size'] or hashlib.sha256(raw).hexdigest()!=pin['sha256']:raise ValueError('external pin')
 c=json.loads(raw)['capture'];a=c['arms']['factor'];s=a['probe_subjects'];p={(r['source'],r['context'],r['mode']):r for r in a['prototypes']};h={(r['source'],r['context'],r['mode']):r for r in a['read']};out={}
 for ctx in ('A','D','E'):
    rows=[]
    for key in s:
        fit=[total(p[k,ctx,'keyed']) for k in s if k!=key];own=total(p[key,ctx,'keyed']);baseline=total(h[key,ctx,'keyed']);scheduled=sum(map(sum,a['budgets'][ctx][key]));actual=total(h[key,ctx,'cal_keyed']);assert scheduled==min(fit)==actual
        rows.append(dict(source=key,fit_totals=fit,own_fit_diagnostic=own,held_keyed=baseline,held_cal=actual,delta=actual-baseline,breach=actual>baseline))
    out[ctx]=dict(rows=rows,attempts=len(rows),breaches=sum(x['breach'] for x in rows),max_breach=max(0,max(x['delta'] for x in rows)),aggregate_keyed=sum(x['held_keyed'] for x in rows),aggregate_cal=sum(x['held_cal'] for x in rows),abs_breach_sum=sum(max(x['delta'],0) for x in rows))
 return dict(name=name,seed=c['manifest']['seed'],new_physical_ticks=0,contexts=out)

def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--pins',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();pins=json.loads(a.pins.read_text());r=[]
 for f in a.paths:
    name=f'{f.parent.name}/{f.name}';r.append(evaluate(f.read_bytes(),name,pins[name]))
 a.out.write_text(json.dumps(r,sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
