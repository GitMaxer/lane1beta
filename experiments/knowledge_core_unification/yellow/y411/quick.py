"""Bounded prefix-only receipt audit; full M reconstruction remains separate."""
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
from .audit import check_prefix,SEEDS,MODES
from ..y410.latch import fit

def evaluate(raw,name,pin):
 if len(raw)!=pin['size'] or hashlib.sha256(raw).hexdigest()!=pin['sha256']:raise ValueError('external file pin')
 c=json.loads(raw)['capture'];m=c['manifest'];ar=c['arms']['factor'];assert m['seed'] in SEEDS and c['rollback_exact'] and c['no_native_training']
 s=ar['probe_subjects'];table={(r['source'],r['mode']):r for r in ar['read']};protos={r['source']:r['rows'] for r in ar['prototypes'] if r['mode']=='cal_keyed'};assert len(s)==4 and len(table)==32 and set(protos)==set(s)
 plan=fit(protos);actual=1296;out={}
 for name0 in ('early','stale'):
    seen=set();rows=[]
    for r in ar[name0]:
        k=(r['source'],r['mode']);assert k not in seen and k[0] in s and k[1] in MODES;seen.add(k)
        z=check_prefix(r,table[k],plan,name0=='stale',m['amplitudes']);rows.append(z);actual+=z['executed_ticks']
    assert len(seen)==16;out[name0]=rows
 assert actual==c['physical_ticks']
 return dict(name=name,seed=m['seed'],physical_ticks=actual,prefix_exact=True,scope='prefix-only actual frames; full frozen-M/strict cell audit separate',live=out)

def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--pins',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();pins=json.loads(a.pins.read_text());r=[]
 for f in a.paths:
    name=f'{f.parent.name}/{f.name}';r.append(evaluate(f.read_bytes(),name,pins[name]))
 a.out.write_text(json.dumps(r,sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
