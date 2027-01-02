"""Summarize complete R21/R22 locked result files; no benchmark selection."""
import argparse,json,statistics
from pathlib import Path

def ratio(a,b):return a/b if b else None

def summary(result):
    panels=result['panels']
    if len(panels)!=7:raise ValueError('require all seven completed panels')
    arms=tuple(panels[0]['arms']);regimes=tuple(panels[0]['arms']['direct']['regimes']);out=[]
    for p in panels:
        z=dict(label=p['label'],pages=p['pages'],width=p['width'],bases=p['bases'],length=p['length'],retained_cap=p['retained_cap'],working_cap=p['working_cap'],regimes={})
        for rg in regimes:
            d=p['arms']['direct']['regimes'][rg];r=p['arms']['anchor_R20']['regimes'][rg]
            values={}
            for arm,x in p['arms'].items():
                a=x['regimes'][rg]
                values[arm]=dict(exact=a['exact'],cold_ms=a['cold_median_ms'],warm_ms=a['warm_median_ms'],
                    source_vs_direct=ratio(a['source_payload'],d['source_payload']),source_vs_R20=ratio(a['source_payload'],r['source_payload']),
                    cold_proxy_vs_direct=ratio(a['cold_logical_score_bytes'],d['cold_logical_score_bytes']),cold_proxy_vs_R20=ratio(a['cold_logical_score_bytes'],r['cold_logical_score_bytes']),
                    local_vs_R20=ratio(a['local_matrix_or_anchor'],r['local_matrix_or_anchor']),
                    source_hash=a['source_receipt_hash'],qual_hash=a['group_qual_hash_bytes'],group_censuses=a['grouped_censuses'],
                    retained=x['retained']+a['retained_anchor_max'],working_peak=a['working_peak_sample'],working_cap_sample_pass=a['working_cap_passed_sample'],
                    anchor_refreshes=max(0,a['anchor_builds']-p['bases']) if arm.startswith(('anchor','orthogonal','minimum'))else 0,
                    evictions=a['anchor_evictions'],probe_interactions=a['probe_query_interactions'],direct_mask_fallback=a['fallback'],
                    orthogonal_rows=a.get('orthogonal_rows',0),orthogonal_fallback_contexts=a.get('fallback_contexts',0),orthogonal_fallback_rows=a.get('fallback_rows',0))
            equal=[k for k in arms if k not in ('energy32','pca32') and values[k]['retained']<=p['retained_cap']]
            z['regimes'][rg]=dict(arms=values,best_equal_cap_warm=min(equal,key=lambda k:values[k]['warm_ms']),best_equal_cap_cold=min(equal,key=lambda k:values[k]['cold_ms']))
        out.append(z)
    totals={arm:dict(exact=sum(p['arms'][arm]['regimes'][rg]['exact']for p in panels for rg in regimes),
                     group_censuses=sum(p['arms'][arm]['regimes'][rg]['grouped_censuses']for p in panels for rg in regimes),
                     single_censuses=sum(p['arms'][arm]['regimes'][rg]['single_censuses']for p in panels for rg in regimes),
                     source_hash=sum(p['arms'][arm]['regimes'][rg]['source_receipt_hash']for p in panels for rg in regimes),
                     group_qual_hash=sum(p['arms'][arm]['regimes'][rg]['group_qual_hash_bytes']for p in panels for rg in regimes),
                     working_cap_samples_failed=sum(not p['arms'][arm]['regimes'][rg]['working_cap_passed_sample']for p in panels for rg in regimes),
                     max_retained_vs_equal_cap=max((p['arms'][arm]['retained']+p['arms'][arm]['regimes'][rg]['retained_anchor_max'])/p['retained_cap']for p in panels for rg in regimes))for arm in arms}
    by_regime={}
    for rg in regimes:
        by_regime[rg]={}
        for arm in arms:
            xx=[p['regimes'][rg]['arms'][arm]for p in out]
            by_regime[rg][arm]=dict(median_source_vs_R20=statistics.median(x['source_vs_R20']for x in xx if x['source_vs_R20'] is not None),
              median_cold_proxy_vs_R20=statistics.median(x['cold_proxy_vs_R20']for x in xx if x['cold_proxy_vs_R20'] is not None),
              median_cold_vs_R20=statistics.median(x['cold_ms']/p['regimes'][rg]['arms']['anchor_R20']['cold_ms']for p,x in zip(out,xx)),
              median_warm_vs_R20=statistics.median(x['warm_ms']/p['regimes'][rg]['arms']['anchor_R20']['warm_ms']for p,x in zip(out,xx)),
              anchor_refreshes=sum(x['anchor_refreshes']for x in xx),evictions=sum(x['evictions']for x in xx),
              max_retained=max(x['retained']for x in xx),best_equal_cap_warm=sum(p['regimes'][rg]['best_equal_cap_warm']==arm for p in out),best_equal_cap_cold=sum(p['regimes'][rg]['best_equal_cap_cold']==arm for p in out))
    return dict(policy_sha=result['policy_sha'],totals=totals,by_regime=by_regime,panels=out,microbench=result.get('microbench'))
def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(summary(json.loads(a.input.read_text())),indent=2)+'\n')
if __name__=='__main__':main()
