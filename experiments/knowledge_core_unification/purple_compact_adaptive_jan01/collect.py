"""Small aggregate with both frozen versions and independent supplemental panels."""
from pathlib import Path
from statistics import median
import json

def summarize(data):
    modes=list(data[0]['phases'][0]['rows']);out={}
    for mode in modes:
        rows=[p['rows'][mode]for w in data for p in w['phases']]
        out[mode]=dict(total_ms=sum(r['total_ms']for r in rows),median_phase_ms=median(r['total_ms']for r in rows),audit_positive=sum(r['audit_positive']for r in rows),
                       audit_negative=sum(r['audit_negative']for r in rows),scheduled_positive=sum(r['scheduled_positive']for r in rows),scheduled_negative=sum(r['scheduled_negative']for r in rows),
                       semantic=sum(len(r['semantic'])for r in rows),max_reference_error=max(r['max_reference_error']for r in rows),max_proposal_error=max(s['error']for r in rows for s in r['semantic']))
    worlds=[]
    for w in data:
        worlds.append(dict(seed=w['seed'],n=w['n'],regime=w['regime'],model_sha256=w['model_sha256'],total_ms={m:sum(p['rows'][m]['total_ms']for p in w['phases'])for m in modes},
                           final_cache={m:w['phases'][-1]['rows'][m]['after']for m in modes},phases=[dict(phase=p['phase'],workload=p['workload'],total_ms={m:p['rows'][m]['total_ms']for m in modes})for p in w['phases']]))
    strict=[p['strict']for w in data for p in w['phases']]
    return dict(controls=out,worlds=worlds,strict={k:sum(r[k]for r in strict)for k in ('recovered','refused','negative')})
def main():
    loc=Path(__file__).parent
    v1=json.loads((loc/'results_v1.json').read_text());v2=json.loads((loc/'results.json').read_text());hetero=json.loads((loc/'heterogeneous_results.json').read_text())
    paired=json.loads((loc/'paired_results.json').read_text());failure=json.loads((loc/'failure_results.json').read_text());memory=[json.loads(p.read_text())for p in sorted(loc.glob('memory_*.json'))]
    pairs=[]
    for w in paired:
        modes=list(w['phases'][0]['summary']);rows=[r for p in w['phases']for r in p['rows']]
        pairs.append(dict(seed=w['seed'],regime=w['regime'],controls={m:dict(total_ms=sum(p['summary'][m]['total_ms']for p in w['phases']),positive=sum(p['summary'][m]['positive']for p in w['phases']),negative=sum(p['summary'][m]['negative']for p in w['phases']))for m in modes},
                          ratios={ref:median(r['timing']['adaptive_2m']/r['timing'][ref]for r in rows)for ref in ('dense_2m','walsh_2m','packed_flat')},
                          tiny_vs_walsh=median(r['timing']['adaptive_256k']/r['timing']['walsh_256k']for r in rows)))
    summary=dict(v1=summarize(v1),v2=summarize(v2),heterogeneous=summarize([hetero]),paired=pairs,memory=memory,failure=failure)
    (loc/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary['v2']['controls'],indent=2))
if __name__=='__main__':main()
