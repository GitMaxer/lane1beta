"""Verify equivalence of fit and frozen M across separately executed wording arms."""
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path

def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def check(a,b):
    a=a['capture'];b=b['capture'];seed=a['manifest']['seed']
    if a['manifest']!=b['manifest'] or seed!=b['manifest']['seed']:raise ValueError('initial cohort drift')
    x,y=a['arms']['factor'],b['arms']['factor']
    if set(x)!=set(y):raise ValueError('arm shape')
    exact={}
    for k in sorted(set(x)-{'read'}):
        u=canonical(x[k]);v=canonical(y[k])
        if u!=v:raise ValueError('fit/owner mismatch: '+k)
        exact[k]=hashlib.sha256(u).hexdigest()
    u={(r['source'],r['mode']):r for r in x['read']};v={(r['source'],r['mode']):r for r in y['read']}
    if set(u)!=set(v) or len(u)!=len(x['read']) or len(v)!=len(y['read']):raise ValueError('held arms differ')
    for k,r in u.items():
        t=v[k]
        if r['cue']==t['cue'] or r['ids']==t['ids']:raise ValueError('wording not changed')
        for name in ('source','context','snapshot','kind','mode','resolved','drive_source','drive','configured_mass'):
            if r[name]!=t[name]:raise ValueError('held protocol mismatch: '+name)
    return dict(seed=seed,fit_fields_exact=exact,held_wording_changes=len(u),same_source_and_role_receipts=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('primary',type=Path);p.add_argument('secondary',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    seeds=(25301,25303,25307);r=[check(json.loads((a.primary/f'{s}.json').read_text()),json.loads((a.secondary/f'{s}.json').read_text())) for s in seeds]
    a.out.write_text(json.dumps(r,sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
