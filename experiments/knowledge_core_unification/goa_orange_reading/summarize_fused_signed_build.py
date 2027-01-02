"""Summarize complete locked R26 matched-setup and held end-to-end results."""
import argparse,json,statistics
from pathlib import Path

def ratio(a,b):return a/b if b else None

def summary(result):
    panels=result['panels']
    if len(panels)!=7:raise ValueError('require all seven completed panels')
    arms=tuple(panels[0]['arms']);regimes=tuple(panels[0]['arms']['direct']['regimes']);out=[];by_regime={}
    for p in panels:
        z=dict(label=p['label'],pages=p['pages'],width=p['width'],retained_cap=p['retained_cap'],working_cap=p['working_cap'],regimes={})
        for rg in regimes:
            q={};old=p['arms']['inventory64_8']['regimes'][rg];fused=p['arms']['fused64_8']['regimes'][rg];direct=p['arms']['direct']['regimes'][rg]
            assert old['inventory_pattern_shas']==fused['inventory_pattern_shas']
            assert old['retained_anchor_max']==fused['retained_anchor_max'] and old['max_joint_summary']==fused['max_joint_summary']
            assert old['inventory_preflight_stock_interactions']==fused['inventory_preflight_stock_interactions']
            for arm,x in p['arms'].items():
                a=x['regimes'][rg]
                q[arm]=dict(exact=a['exact'],sequences=a['sequences'],length=a['length'],cold_ms=a['cold_median_ms'],warm_ms=a['warm_median_ms'],
                    retained=x['retained']+a['retained_anchor_max'],max_joint_meta=a['max_joint_summary'],patterns=a['max_selected_patterns'],
                    source_payload=a['source_payload'],source_ratio_direct=ratio(a['source_payload'],direct['source_payload']),local_bytes=a['local_matrix_or_anchor'],
                    cold_audited_proxy=a['cold_logical_score_bytes'],cold_legacy_proxy=a['cold_legacy_score_bytes'],
                    build_audit=a['joint_build_operation_proxy'],build_legacy=a['joint_build_local_bytes'],build_macs=a['joint_build_macs'],build_cpu=a['joint_build_cpu_ms'],
                    qualifier_hash=a['group_qual_hash_bytes'],group_censuses=a['grouped_censuses'],working_peak=a['working_peak_sample'],working_cap_pass=a['working_cap_passed_sample'])
            same=dict(build_audit_ratio=ratio(fused['joint_build_operation_proxy'],old['joint_build_operation_proxy']),
                build_legacy_ratio=ratio(fused['joint_build_local_bytes'],old['joint_build_local_bytes']),
                build_cpu_ratio=ratio(fused['joint_build_cpu_ms'],old['joint_build_cpu_ms']),
                build_mac_ratio=ratio(fused['joint_build_macs'],old['joint_build_macs']),
                cold_audit_ratio=ratio(fused['cold_logical_score_bytes'],old['cold_logical_score_bytes']),
                cold_legacy_ratio=ratio(fused['cold_legacy_score_bytes'],old['cold_legacy_score_bytes']),
                cold_cpu_ratio=ratio(fused['cold_median_ms'],old['cold_median_ms']),
                warm_cpu_ratio=ratio(fused['warm_median_ms'],old['warm_median_ms']),
                source_ratio=ratio(fused['source_payload'],old['source_payload']),local_ratio=ratio(fused['local_matrix_or_anchor'],old['local_matrix_or_anchor']),
                peak_ratio=ratio(fused['working_peak_sample'],old['working_peak_sample']),
                source_score_equal=fused['source_payload']==old['source_payload'],pattern_equal=True)
            z['regimes'][rg]=dict(arms=q,matched=same,best_equal_cap_cold=min(q,key=lambda a:q[a]['cold_ms']),best_equal_cap_warm=min(q,key=lambda a:q[a]['warm_ms']))
        out.append(z)
    totals={arm:dict(exact=sum(p['arms'][arm]['regimes'][rg]['exact']for p in panels for rg in regimes),
                     group_censuses=sum(p['arms'][arm]['regimes'][rg]['grouped_censuses']for p in panels for rg in regimes),
                     single_censuses=sum(p['arms'][arm]['regimes'][rg]['single_censuses']for p in panels for rg in regimes),
                     source_hash=sum(p['arms'][arm]['regimes'][rg]['source_receipt_hash']for p in panels for rg in regimes),
                     qualifier_hash=sum(p['arms'][arm]['regimes'][rg]['group_qual_hash_bytes']for p in panels for rg in regimes),
                     working_cap_samples_failed=sum(not p['arms'][arm]['regimes'][rg]['working_cap_passed_sample']for p in panels for rg in regimes))for arm in arms}
    for rg in regimes:
        xx=[p['regimes'][rg]['matched']for p in out]
        by_regime[rg]={f'median_{k}':statistics.median(v[k]for v in xx if v[k]is not None)for k in xx[0]if k not in ('source_score_equal','pattern_equal')and any(v[k]is not None for v in xx)}
        by_regime[rg].update(fused_best_equal_cap_cold=sum(p['regimes'][rg]['best_equal_cap_cold']=='fused64_8'for p in out),
            fused_best_equal_cap_warm=sum(p['regimes'][rg]['best_equal_cap_warm']=='fused64_8'for p in out),source_score_equal=sum(v['source_score_equal']for v in xx))
    micro=result['microbench'];micro_by={}
    for pc in (1,5,8,26,94):
        x=[v for v in micro if v['patterns']==pc]
        micro_by[str(pc)]={f'median_{label}_ratio':statistics.median(v[f'fused_{label}']/v[f'old_{label}']for v in x)for label in ('ms','peak','legacy','macs','audit')}
        micro_by[str(pc)].update(oracle_checks=sum(v['oracle_checks']for v in x),max_encoded_difference=max(v['max_encoded_difference']for v in x))
    return dict(policy_sha=result['policy_sha'],totals=totals,by_regime=by_regime,microbench_by_patterns=micro_by,panels=out)
def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(summary(json.loads(a.input.read_text())),indent=2)+'\n')
if __name__=='__main__':main()
