from pathlib import Path
import json
from statistics import median
D=Path(__file__).parent
def read(name):return json.loads((D/name).read_text())
def aggregate(w):
    out={}
    for m,b in w['builds'].items():
        rows=[p['rows'][m]for p in w['phases']];up=[p['updates'][m]for p in w['phases']if m in p['updates']];layout=[r['layout']for r in rows]
        out[m]=dict(build_ms=b['ms'],planner_ms=b['stats'].get('planner_ms'),read_ms=sum(r['read_ms']for r in rows),proposal_ms=sum(r['proposal_ms']for r in rows),refresh_ms=sum(u['total_ms']for u in up),refresh_median_ms=median([u['total_ms']for u in up])if up else 0.,initial=layout[0],final=layout[-1],max_condition=max(l['condition_max']for l in layout),max_combined=max(l['allocation']['combined']for l in layout),audit_positive=sum(r['audit_positive']for r in rows),audit_negative=sum(r['audit_negative']for r in rows),scheduled_positive=sum(r['positive']for r in rows),scheduled_negative=sum(r['negative']for r in rows),semantic=sum(len(r['semantic'])for r in rows),semantic_max_error=max((s['error']for r in rows for s in r['semantic']),default=0.),source_checks=sum(u['plan']['source_checks']for u in up),verified=sum(u['metrics']['verification_fact_reads']for u in up),unchanged=sum(u['unchanged']for u in up),reused=sum(u['reused']for u in up),fallbacks=sum(u['plan'].get('global_fallback',False)for u in up))
    return dict(seed=w['seed'],regime=w['regime'],n=w['n'],phases=len(w['phases']),cap=w['cap'],layout_budget=w['layout_budget'],rows=out)
if __name__=='__main__':
    result={name:[aggregate(w)for w in read(name+'.json')]for name in ('dev_results_v1','dev_results_v2','dev_results','held_results')}
    result['tight']=read('tight_results.json');result['memory']={p.stem:read(p.name)for p in sorted(D.glob('memory_*.json'))}
    (D/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
