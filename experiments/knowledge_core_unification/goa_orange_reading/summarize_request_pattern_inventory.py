"""Summarize complete locked R25 short+long outcomes, actual cap/plan accounting."""
import argparse,json,statistics
from pathlib import Path

def ratio(a,b):return a/b if b else None

def summary(result):
    panels=result['panels']
    if len(panels)!=7:raise ValueError('require all seven completed panels')
    arms=tuple(panels[0]['arms']);regimes=tuple(panels[0]['arms']['direct']['regimes']);inv=tuple(a for a in arms if a.startswith('inventory'));out=[];by_regime={}
    for p in panels:
        z=dict(label=p['label'],pages=p['pages'],width=p['width'],retained_cap=p['retained_cap'],working_cap=p['working_cap'],regimes={})
        for rg in regimes:
            q={};full=p['arms']['joint64_full']['regimes'][rg];compact=p['arms']['joint64_compact']['regimes'][rg];direct=p['arms']['direct']['regimes'][rg]
            for arm,x in p['arms'].items():
                a=x['regimes'][rg];n=a['sequences'];control=p['arms']['slab16_orthogonal'if '16_' in arm else'slab64_orthogonal']['regimes'][rg]
                d=dict(exact=a['exact'],sequences=n,length=a['length'],cold_ms=a['cold_median_ms'],warm_ms=a['warm_median_ms'],
                    retained=x['retained']+a['retained_anchor_max'],max_group_metadata=a['max_total_group_metadata'],max_joint_metadata=a['max_joint_summary'],
                    source_payload=a['source_payload'],local_bytes=a['local_matrix_or_anchor'],cold_proxy=a['cold_logical_score_bytes'],
                    source_receipt_hash=a['source_receipt_hash'],qual_hash=a['group_qual_hash_bytes'],group_censuses=a['grouped_censuses'],working_peak=a['working_peak_sample'],working_cap_pass=a['working_cap_passed_sample'],
                    group_prune_fraction=ratio(a['groups_pruned'],a['groups_screened']),joint_prune_fraction=ratio(a['joint_pruned_groups'],a['groups_screened']),joint_build_bytes=a['joint_build_local_bytes'],joint_build_macs=a['joint_build_macs'],
                    source_ratio_direct=ratio(a['source_payload'],direct['source_payload']),local_ratio_slab=ratio(a['local_matrix_or_anchor'],control['local_matrix_or_anchor']),
                    cold_proxy_ratio_slab=ratio(a['cold_logical_score_bytes'],control['cold_logical_score_bytes']),cold_cpu_ratio_slab=ratio(a['cold_median_ms'],control['cold_median_ms']),
                    cold_proxy_ratio_compact64=ratio(a['cold_logical_score_bytes'],compact['cold_logical_score_bytes']),cold_cpu_ratio_compact64=ratio(a['cold_median_ms'],compact['cold_median_ms']),
                    cold_proxy_ratio_full64=ratio(a['cold_logical_score_bytes'],full['cold_logical_score_bytes']),cold_cpu_ratio_full64=ratio(a['cold_median_ms'],full['cold_median_ms']),
                    joint_build_ratio_compact64=ratio(a['joint_build_local_bytes'],compact['joint_build_local_bytes']),joint_macs_ratio_compact64=ratio(a['joint_build_macs'],compact['joint_build_macs']),
                    metadata_ratio_compact64=ratio(a['max_total_group_metadata'],compact['max_total_group_metadata']),
                    metadata_leq_slab16=a['max_total_group_metadata']<=p['arms']['slab16_orthogonal']['regimes'][rg]['max_total_group_metadata'])
                if arm in inv:
                    d.update(selected_avg=a['inventory_selected_patterns']/n,selected_max=a['max_selected_patterns'],distinct_avg=a['inventory_distinct_patterns']/n,
                      omitted_fraction=ratio(a['inventory_omitted_occurrences'],a['inventory_valid_requests']),unsupported_group_fraction=ratio(a['joint_unsupported_groups'],a['groups_screened']),
                      preflight_interactions=a['inventory_preflight_stock_interactions'],actual_interactions=a['stock_query_interactions'],
                      preflight_interaction_ratio=ratio(a['inventory_preflight_stock_interactions'],a['stock_query_interactions']),
                      preflight_bytes=a['inventory_preflight_query_bytes'],preflight_cpu_ms=a['inventory_preflight_cpu_ms'],preflight_cpu_fraction=ratio(a['inventory_preflight_cpu_ms'],a['grouped_cpu_ms']),
                      budget_limited=a['inventory_budget_limited_patterns'],invalid_requests=a['inventory_invalid_requests'])
                q[arm]=d
            equal=[arm for arm,x in q.items()if x['retained']<=p['retained_cap']]
            z['regimes'][rg]=dict(arms=q,best_equal_cap_cold=min(equal,key=lambda a:q[a]['cold_ms']),best_equal_cap_warm=min(equal,key=lambda a:q[a]['warm_ms']))
        out.append(z)
    totals={arm:dict(exact=sum(p['arms'][arm]['regimes'][rg]['exact']for p in panels for rg in regimes),
                     group_censuses=sum(p['arms'][arm]['regimes'][rg]['grouped_censuses']for p in panels for rg in regimes),
                     single_censuses=sum(p['arms'][arm]['regimes'][rg]['single_censuses']for p in panels for rg in regimes),
                     source_hash=sum(p['arms'][arm]['regimes'][rg]['source_receipt_hash']for p in panels for rg in regimes),
                     qualifier_hash=sum(p['arms'][arm]['regimes'][rg]['group_qual_hash_bytes']for p in panels for rg in regimes),
                     working_cap_samples_failed=sum(not p['arms'][arm]['regimes'][rg]['working_cap_passed_sample']for p in panels for rg in regimes),
                     max_retained_vs_equal_cap=max((p['arms'][arm]['retained']+p['arms'][arm]['regimes'][rg]['retained_anchor_max'])/p['retained_cap']for p in panels for rg in regimes))for arm in arms}
    for rg in regimes:
        by_regime[rg]={}
        for arm in inv:
            xx=[p['regimes'][rg]['arms'][arm]for p in out]
            ks=('selected_avg','distinct_avg','omitted_fraction','unsupported_group_fraction','preflight_interaction_ratio','preflight_cpu_fraction','group_prune_fraction','joint_prune_fraction','local_ratio_slab','cold_proxy_ratio_slab','cold_cpu_ratio_slab','cold_proxy_ratio_compact64','cold_cpu_ratio_compact64','cold_proxy_ratio_full64','cold_cpu_ratio_full64','joint_build_ratio_compact64','joint_macs_ratio_compact64','metadata_ratio_compact64')
            z={f'median_{k}':statistics.median(v[k]for v in xx if v[k]is not None)for k in ks if any(v[k]is not None for v in xx)}
            z.update(best_equal_cap_cold=sum(p['regimes'][rg]['best_equal_cap_cold']==arm for p in out),best_equal_cap_warm=sum(p['regimes'][rg]['best_equal_cap_warm']==arm for p in out),
                     metadata_leq_slab16=sum(v['metadata_leq_slab16']for v in xx),max_selected=max(v['selected_max']for v in xx))
            by_regime[rg][arm]=z
    return dict(policy_sha=result['policy_sha'],totals=totals,by_regime=by_regime,panels=out)
def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(summary(json.loads(a.input.read_text())),indent=2)+'\n')
if __name__=='__main__':main()
