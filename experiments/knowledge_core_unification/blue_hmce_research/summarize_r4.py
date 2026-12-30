#!/usr/bin/env python3
"""Aggregate frozen R4 reports; no post-hoc geometry tuning."""
import argparse,json
from pathlib import Path
from collections import defaultdict,Counter
from dyad_binding import VARIANTS,TASKS,SEEDS,FAMILIES

def aggregate(paths):
    ds=[json.loads(p.read_text())for p in paths];out={'worlds':len(ds),'sources':sum(d['source_rows']for d in ds),'geometry_receipts':sum(d['geometry_receipts']for d in ds),'elapsed_s':sum(d['elapsed_s']for d in ds),'peak_rss_kib':max(d['peak_rss_kib']for d in ds),'calibration':[],'controls':{},'aggregate':{}}
    for d in ds:
        out['calibration'].append({'seed':d['seed'],'family':d['family'],'global_coefficients':d['global_coefficients'],'local_extra_coefficients':d['local_extra_coefficients'],'qualified':[x['key']for x in d['calibration']if x['qualified']],'calibration':d['calibration']})
    for key in ('max_norm_difference','max_fixed_dot_difference','max_aligned_vector_error','max_transport_angle_error'):out['controls'][key]=max(d['controls'][key]for d in ds)
    out['controls']['anchor_exact']=sum(d['controls']['anchor_exact']for d in ds)
    out['controls']['aligned_prediction_exact_by_task']={k:sum(d['controls']['aligned_prediction_exact_by_task'][k]for d in ds)for k in TASKS}
    for family in ('all',*FAMILIES):
        dd=[d for d in ds if family=='all'or d['family']==family];out['aggregate'][family]={}
        if not dd:continue
        for space in ('typed64','physical64'):
            a={};out['aggregate'][family][space]=a
            for v in VARIANTS:
                a[v]={}
                for panel in ('held_seen','held_pair','held_order','held_joint','held_unknown'):
                    rr=[d['results'][space+'__'+v]['panels'][panel]for d in dd];p={'n':sum(r['n']for r in rr),'known':sum(r['known']for r in rr)}
                    if panel!='held_unknown':p['tasks']={k:sum(r['tasks'][k]['correct']for r in rr)for k in TASKS}
                    p['pairs']={}
                    for key in ('role_pair','path_pair','paraphrase_pair'):
                        vv=[r['pairs'][key]for r in rr];p['pairs'][key]={k:sum(r[k]for r in vv)for k in vv[0] if isinstance(vv[0][k],int)}
                    a[v][panel]=p
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=aggregate(a.paths);a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
