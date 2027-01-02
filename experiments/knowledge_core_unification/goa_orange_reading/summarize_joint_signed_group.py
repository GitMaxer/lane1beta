"""Summarize complete locked R24 outcomes with same-resolution/metadata controls."""
import argparse,json,statistics
from pathlib import Path
from .summarize_anchor_followons import summary as base_summary

def summary(result):
    base=base_summary(result);panels=result['panels'];regimes=tuple(panels[0]['arms']['direct']['regimes'])
    arms=tuple(k for k in panels[0]['arms']if k.startswith('joint'));out=[];by_regime={}
    for p in panels:
        z=dict(label=p['label'],pages=p['pages'],width=p['width'],bases=p['bases'],regimes={})
        for rg in regimes:
            q={}
            for arm in arms:
                control='slab16_orthogonal'if arm.startswith('joint16')else'slab64_orthogonal'
                a=p['arms'][arm]['regimes'][rg];c=p['arms'][control]['regimes'][rg];cross=p['arms']['slab16_orthogonal']['regimes'][rg]
                screened=a['groups_screened'];surv=screened-a['groups_pruned'];meta=(a['group_summary_bytes']+a['joint_summary_bytes'])/p['bases']
                q[arm]=dict(control=control,exact=a['exact'],screened=screened,pruned=a['groups_pruned'],rows_pruned=a['rows_group_pruned'],
                    control_pruned=c['groups_pruned'],control_rows_pruned=c['rows_group_pruned'],false_survivors=a['groups_false_surviving'],control_false_survivors=c['groups_false_surviving'],
                    group_prune_fraction=a['groups_pruned']/max(screened,1),control_prune_fraction=c['groups_pruned']/max(c['groups_screened'],1),
                    false_survivor_fraction=a['groups_false_surviving']/max(surv,1),joint_valid=a['joint_valid_groups'],joint_pruned=a['joint_pruned_groups'],
                    joint_unsupported=a['joint_unsupported_groups'],joint_fallback=a['joint_fallback_groups'],independent_groups=a['independent_groups'],
                    joint_prune_fraction=a['joint_pruned_groups']/max(screened,1),unsupported_fraction=a['joint_unsupported_groups']/max(screened,1),
                    source_ratio=a['source_payload']/c['source_payload'],local_ratio=a['local_matrix_or_anchor']/max(c['local_matrix_or_anchor'],1),
                    cold_proxy_ratio=a['cold_logical_score_bytes']/c['cold_logical_score_bytes'],cold_cpu_ratio=a['cold_median_ms']/c['cold_median_ms'],
                    warm_cpu_ratio=a['warm_median_ms']/c['warm_median_ms'],cold_ms=a['cold_median_ms'],control_cold_ms=c['cold_median_ms'],
                    metadata_bytes=meta,control_metadata_bytes=c['group_summary_bytes']/p['bases'],cross_slab16_metadata_bytes=cross['group_summary_bytes']/p['bases'],
                    cross_slab16_equal_or_lower_metadata=meta<=cross['group_summary_bytes']/p['bases'],cross_slab16_rows_pruned=cross['rows_group_pruned'],
                    cross_slab16_local_ratio=a['local_matrix_or_anchor']/max(cross['local_matrix_or_anchor'],1),
                    cross_slab16_cold_proxy_ratio=a['cold_logical_score_bytes']/cross['cold_logical_score_bytes'],cross_slab16_cold_cpu_ratio=a['cold_median_ms']/cross['cold_median_ms'],
                    retained_anchor=a['retained_anchor_max'],joint_build_bytes=a['joint_build_local_bytes'],joint_build_macs=a['joint_build_macs'],
                    joint_scan_bytes=a['joint_scan_bytes'],joint_query_work_bytes=a['joint_query_work_bytes'],observe_bytes=a['row_observation_bytes'],
                    joint_build_cpu=a['joint_build_cpu_ms'],joint_bound_cpu=a['joint_bound_cpu_ms'],working_peak=a['working_peak_sample'],working_cap_sample_pass=a['working_cap_passed_sample'])
            z['regimes'][rg]=q
        out.append(z)
    for rg in regimes:
        by_regime[rg]={}
        for arm in arms:
            xx=[p['regimes'][rg][arm]for p in out]
            by_regime[rg][arm]=dict(**{f'median_{k}':statistics.median(x[k]for x in xx)for k in ('group_prune_fraction','control_prune_fraction','false_survivor_fraction','joint_prune_fraction','unsupported_fraction','source_ratio','local_ratio','cold_proxy_ratio','cold_cpu_ratio','warm_cpu_ratio')},
                **{f'total_{k}':sum(x[k]for x in xx)for k in ('screened','pruned','rows_pruned','control_rows_pruned','false_survivors','control_false_survivors','joint_valid','joint_pruned','joint_unsupported','independent_groups','joint_build_macs')},
                equal_or_lower_metadata_than_slab16=sum(x['cross_slab16_equal_or_lower_metadata']for x in xx))
    return dict(policy_sha=result['policy_sha'],totals=base['totals'],matched_group_controls=by_regime,panels=out,all_controls=base['panels'])
def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(summary(json.loads(a.input.read_text())),indent=2)+'\n')
if __name__=='__main__':main()
