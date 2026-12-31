"""Ordered actual CA3 cleanup signatures for two-token source probes.
Do not collapse a multi-pole clause into the final row. Distinguish exact
selected-vector collision, row-ID reuse and native expression."""
import argparse,json
from pathlib import Path
from collections import defaultdict
def audit(path):
    x=json.loads(path.read_text());a=x['arms']['M0'];cases={r['prompt']:r for r in x['cases']};by=defaultdict(list)
    for r in a['transport']:by[r['prompt']].append(r)
    out={}
    rows={r['case_id']:r for r in a['post']['rows']}
    for field in ('raw_sha','presented_sha','selected_sha','selected_index'):
        sig={p:tuple(r[field]for r in rr)for p,rr in by.items()}
        group=defaultdict(list)
        for p,k in sig.items():group[k].append(cases[p])
        train={sig[p]for p,r in cases.items()if r['split']=='train'and p in sig}
        joint=[r for p,r in cases.items()if r['split']=='newjoint'and p in sig]
        reused=[r for r in joint if sig[r['prompt']]in train]
        collisions=[r for v in group.values()if len({r['expected'][0]for r in v})>1 for r in v]
        out[field]=dict(signatures=len(group),case_n=len(sig),multi_expected_cases=len(collisions),newjoint_n=len(joint),newjoint_reuses_train=len(reused),newjoint_reuse_exact=sum(rows[r['key']]['completed_correct']for r in reused))
    first={}
    for field in ('raw_sha','presented_sha','selected_sha','selected_index'):
        sig={p:rr[0][field]for p,rr in by.items()}
        group=defaultdict(list)
        for p,k in sig.items():group[k].append(cases[p])
        train={sig[p]for p,r in cases.items()if r['split']=='train'and p in sig}
        joint=[r for p,r in cases.items()if r['split']=='newjoint'and p in sig]
        first[field]=dict(signatures=len(group),multi_expected_cases=sum(len(v)for v in group.values()if len({r['expected'][0]for r in v})>1),newjoint_reuses_train=sum(sig[r['prompt']]in train for r in joint))
    # Detached source-factor coverage of historical first physical rows. The
    # source-derived teacher pairs were acquired before evaluation; no query
    # target token is supplied to any actual native run here.
    historical=defaultdict(set)
    for p,r in cases.items():
        if r['split']=='train' and p in by:historical[by[p][0]['selected_index']].add(tuple(r['expected_factors'][0]))
    unique={i:next(iter(v))for i,v in historical.items()if len(v)==1}
    cov=[]
    for p,r in cases.items():
        if r['split']!='newjoint'or p not in by:continue
        t=tuple(r['expected_factors'][0]);row=by[p][0]['selected_index']
        cov.append(dict(key=r['key'],first_row=row,row_observed_factor_pair=unique.get(row),factor1_rows=sorted(i for i,v in unique.items()if v[0]==t[0]),factor2_rows=sorted(i for i,v in unique.items()if v[1]==t[1]),exact_pair_rows=sorted(i for i,v in unique.items()if v==t)))
    return dict(seed=x['seed'],mode=x['mode'],status=x['status'],first_cleanup_signatures=first,source_factor_bank_rows=len(unique),newjoint_two_factor_coverage=sum(bool(v['factor1_rows']and v['factor2_rows'])for v in cov),newjoint_factor_coverage=cov,ordered_read_counts={str(n):sum(len(v)==n for v in by.values())for n in set(map(len,by.values()))},signatures=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--paths',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[audit(p)for p in a.paths];a.out.write_text(json.dumps(rows,indent=2));print(rows)
