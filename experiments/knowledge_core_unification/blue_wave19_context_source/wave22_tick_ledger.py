"""Count only completed physical receipt stages; no inferred wall-time ticks.
Completed and incomplete/excluded work reported separately.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
PATTERNS=('revision*.json','local1*.json','guard1*.json','guard2_*.json','disc1*.json','uncertainty_native*.json','uncertainty_confirm*_geometry.json','uncertainty_confirm*_typed.json','uncertainty_repair*.json','composition*_geometry.json','composition*_typed.json','hmt_full1*.json','hmt_full_v2_*.json')
def count(x):
    if 'native_ticks'in x and 'arms'not in x:return int(x['native_ticks'])
    t=int(x.get('train_ticks',0))
    for a in list(x.get('arms',{}).values())+list(x.get('repair_arms',{}).values()):
        t+=int(a.get('train_ticks',0))
        for key in ('post','cal','held'):
            if isinstance(a.get(key),dict):t+=int(a[key].get('physical_ticks',0))
    if 'pre'in x:t+=int(x['pre'].get('physical_ticks',0))
    if isinstance(x.get('gate'),dict):t+=int(x['gate'].get('post',{}).get('physical_ticks',0))
    if x.get('status')=='complete' and 'total_actual_ticks'in x:
        assert t==x['total_actual_ticks'],(x.get('seed'),t,x['total_actual_ticks'])
    return t
def ledger(root):
    paths=sorted({p for pat in PATTERNS for p in root.glob(pat)});rows=[]
    for p in paths:
        raw=p.read_bytes();x=json.loads(raw)
        if not isinstance(x,dict)or 'seed'not in x:continue
        n=count(x);rows.append(dict(file=p.name,seed=x['seed'],status=x.get('status'),ticks=n,sha256=sha256(raw).hexdigest(),native_registered_vocab=50257,error=x.get('error')))
    return dict(completed_runs=sum(r['status']=='complete'for r in rows),completed_ticks=sum(r['ticks']for r in rows if r['status']=='complete'),incomplete_verified_ticks=sum(r['ticks']for r in rows if r['status']!='complete'),all_verified_ticks=sum(r['ticks']for r in rows),rows=rows,unrecorded_ticks_excluded=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=ledger(a.root);a.out.write_text(json.dumps(d,indent=2,allow_nan=False));print({k:v for k,v in d.items()if k!='rows'})
