"""Recheck explicit native query/terminal chronology and actual clone SWR receipts."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from collections import Counter
from ziwago.memory.hippocampus import _chronology_key,_chronology_conflicts,_provenance_adjacent

def audit(f):
    previous={};stored=[];q=f['query_receipts']
    for i,r in enumerate(f['chronology']):
        c=r['chronology'];lineage=c['trajectory_id'];p=previous.get(lineage)
        if (r['pair_index']!=i or q[i]['pair_index']!=i or r['query_sha256']!=q[i]['actual_query_sha256']
            or c['tick']!=q[i]['tick_after'] or c['tick']<=q[i]['prep_tick_before']
            or c['step']!=(p['step']+1 if p else 0) or c['previous_tick']!=(p['tick'] if p else None)
            or not r['terminal_frames'] or r['terminal_frames'][0]<=c['tick'] or r['terminal_frames'][-1]!=r['terminal_tick']
            or any(b!=a+1 for a,b in zip(r['terminal_frames'],r['terminal_frames'][1:]))):
            raise ValueError('Broken physical observation/terminal lineage')
        if r['stored']:stored.append(c)
        previous[lineage]=c
    actual=f['resident_chronology'];counts=Counter(_chronology_key(c) for c in actual if c);conflicts=_chronology_conflicts(actual)
    if actual!=stored or len(conflicts) or f['flat_swr_executed']:raise ValueError('Native resident chronology mismatch')
    n=0
    for r,w in zip(f['replay_clone_rows'],f['replay_clone_reports'],strict=True):
        if r['indices']!=w['replayed'] or not w['gate']:raise ValueError('Clone native replay receipt mismatch')
        proved=sum(_provenance_adjacent(actual[a],actual[b],r['step_dir'],counts,conflicts) for a,b in zip(r['indices'],r['indices'][1:]))
        if proved!=w['report']['accepted'] or proved!=r['attested_edges']:raise ValueError('Clone replay edge not observed')
        n+=proved
    return dict(seed=f['seed'],attested=len(stored),native_query_frames_verified=len(q),clone_proven_edges=n,flat_swr_executed=False)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    raw=json.load(a.receipt.open());rows=[audit(f) for f in raw['fixtures']]
    with a.out.open('x') as out:json.dump(dict(status='QUERY_TERMINAL_CHRONOLOGY_RECHECKED_NOT_ACCEPTED',fixtures=rows,release_permitted=False),out,indent=2)
    print(rows)
if __name__=='__main__':main()
