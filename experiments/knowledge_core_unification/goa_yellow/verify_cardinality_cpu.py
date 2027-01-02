"""Verify raw repeat-outcome and previous frozen public qualification parity."""
import argparse,json
from collections import defaultdict
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',required=True,type=Path);p.add_argument('--qualification',required=True,type=Path);a=p.parse_args()
    raw=json.loads(a.raw.read_text());prior=json.loads(a.qualification.read_text());keys=('seed','n','family','factor','mode');by={tuple(x[k] for k in keys):x for x in prior};group=defaultdict(list)
    parity=0;long=0
    for r in raw:
        q=by[tuple(r[k] for k in keys)];o=r['outcome'];assert (o['cert'],o['count'],o['work'],o['status'],o['reason'])==(q['cert'],q['count'],q['work'],q['status'],q['reason']),(r,q)
        if r['prefix']:long+=1
        else:parity+=1
        group[tuple(r[k] for k in (*keys,'prefix','panel'))].append(r)
    for rs in group.values():
        assert len(rs)==3 and sorted((r['measurement'],r['rep']) for r in rs)==[('cpu',0),('cpu',1),('python_alloc',0)]
        assert all(r['outcome']==rs[0]['outcome'] for r in rs)
        for r in rs:
            if r['measurement']=='cpu':assert len(r['times'])==5 and all(x['cpu_ns']>0 and x['wall_ns']>0 for x in r['times'])
            else:assert r['python_peak_bytes']>=r['python_retained_bytes']>=0
    print(dict(rows=len(raw),cases=len(group),prior_parity=parity,long_id_parity=long))
if __name__=='__main__':main()
