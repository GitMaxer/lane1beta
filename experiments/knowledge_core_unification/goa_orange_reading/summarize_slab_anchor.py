"""Summarize complete locked R23 result with matched row-bound controls."""
import argparse,json,statistics
from pathlib import Path
from .summarize_anchor_followons import summary as base_summary

def summary(result):
    base=base_summary(result);panels=result['panels'];regimes=tuple(panels[0]['arms']['direct']['regimes'])
    arms=tuple(k for k in panels[0]['arms']if k.startswith('slab'))
    out=[];by_regime={}
    for p in panels:
        z=dict(label=p['label'],pages=p['pages'],width=p['width'],bases=p['bases'],regimes={})
        for rg in regimes:
            q={}
            for arm in arms:
                control='anchor_R20'if arm.endswith('chord')else'orthogonal_R22'
                a=p['arms'][arm]['regimes'][rg];c=p['arms'][control]['regimes'][rg];screened=a['groups_screened'];surv=screened-a['groups_pruned']
                q[arm]=dict(control=control,exact=a['exact'],screened=screened,pruned=a['groups_pruned'],rows_pruned=a['rows_group_pruned'],
                    false_survivors=a['groups_false_surviving'],group_prune_fraction=a['groups_pruned']/max(screened,1),false_survivor_fraction=a['groups_false_surviving']/max(surv,1),
                    source_ratio=a['source_payload']/c['source_payload'],local_ratio=a['local_matrix_or_anchor']/max(c['local_matrix_or_anchor'],1),
                    cold_proxy_ratio=a['cold_logical_score_bytes']/c['cold_logical_score_bytes'],cold_cpu_ratio=a['cold_median_ms']/c['cold_median_ms'],
                    warm_cpu_ratio=a['warm_median_ms']/c['warm_median_ms'],cold_ms=a['cold_median_ms'],control_cold_ms=c['cold_median_ms'],
                    summary_bytes_per_sequence=a['group_summary_bytes']/p['bases'],retained_anchor=a['retained_anchor_max'],group_build_bytes=a['group_build_local_bytes'],
                    group_scan_bytes=a['group_scan_bytes'],observe_bytes=a['row_observation_bytes'],fallback_blocks=a['group_fallback_blocks'],
                    group_build_cpu=a['group_build_cpu_ms'],group_bound_cpu=a['group_bound_cpu_ms'],working_peak=a['working_peak_sample'],working_cap_sample_pass=a['working_cap_passed_sample'])
            z['regimes'][rg]=q
        out.append(z)
    for rg in regimes:
        by_regime[rg]={}
        for arm in arms:
            xx=[p['regimes'][rg][arm]for p in out]
            by_regime[rg][arm]=dict(**{f'median_{k}':statistics.median(x[k]for x in xx)for k in ('group_prune_fraction','false_survivor_fraction','source_ratio','local_ratio','cold_proxy_ratio','cold_cpu_ratio','warm_cpu_ratio')},
                **{f'total_{k}':sum(x[k]for x in xx)for k in ('screened','pruned','rows_pruned','false_survivors','fallback_blocks')})
    return dict(policy_sha=result['policy_sha'],totals=base['totals'],matched_row_bound_controls=by_regime,panels=out,all_controls=base['panels'])
def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(summary(json.loads(a.input.read_text())),indent=2)+'\n')
if __name__=='__main__':main()
