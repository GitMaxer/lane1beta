"""Postprocess frozen role factorial receipts; no new native calls or fits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from .role_factorial_geometry import vec


def energies(receipts,field):
    groups={}
    for r in receipts:
        if r['kind']=='factorial':groups.setdefault(r['family'],{})[(r['assignment'],r['ask'])]=r
    ans=[]
    for fam,table in groups.items():
        if field not in ('raw','query') and not all(r['event'] for r in table.values()):continue
        x={k:vec(r[field]) for k,r in table.items()}
        ass=(x[0,0]+x[0,1]-x[1,0]-x[1,1])/2
        ask=(x[0,0]+x[1,0]-x[0,1]-x[1,1])/2
        role=(x[0,0]+x[1,1]-x[0,1]-x[1,0])/2
        squares=[float(v@v) for v in (ass,ask,role)];total=sum(squares)
        ans.append(dict(family=fam,split=table[0,0]['split'],assignment_main_l2=float(np.linalg.norm(ass)),
                        question_main_l2=float(np.linalg.norm(ask)),interaction_l2=float(np.linalg.norm(role)),
                        interaction_fraction=squares[2]/total if total>1e-20 else None))
    return ans


def role_gate(geometry):
    """Necessary evidence only; even a pass is not learning or deployment.

    This conservative interpretation was registered before observing the
    4×256 outcomes. Distinct rows/margins alone never permit a claim.
    """
    pairs=geometry['pair_summary'];h=geometry['holdout_against_train']
    expected=sum(p['total'] for p in pairs.values())
    events=sum(p['joint_events'] for p in pairs.values())
    collisions=sum(p['exact'] for p in pairs.values())
    c=geometry['reorder_controls'];neg=geometry['identical_question_control']
    gates=dict(complete_role_events=events==expected and expected>0,no_exact_role_alias=events==expected and collisions==0,
        heldout_pair_direction_all_positive=h['total']>0 and h['positive']==h['total']==h['available'],
        no_reorder_domination=bool(c) and all(x['ratio'] is not None and x['ratio']<=1. for x in c),
        identical_control=bool(neg and neg['exact'] and neg['both_eventful']))
    return dict(pass_necessary_only=all(gates.values()),gates=gates,release_permitted=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('jsonl',type=Path);a=p.parse_args()
    records=[json.loads(line) for line in a.jsonl.open()]
    result={}
    for m in records:
        if m['stage']!='mode':continue
        rec=m['receipts'];name=m['mode'];g=m['geometry']['decoder_input']
        result[name]=dict(observations=len(rec),eventful=sum(x['event'] for x in rec),peak_rss_mib=m['peak_rss_mib'],
           frozen_raw_target_rank_counts={str(rank):sum(x['raw_rank']==rank for x in rec if x['kind']=='factorial') for rank in (1,2,3)},
           energies={f:energies(rec,f) for f in ('raw','query','prep','presented','decoder_input')},
           gate=role_gate(g))
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()
