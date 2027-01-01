"""Summarize every reported timing; no admission/selector tuning."""
import json,glob
from pathlib import Path
import numpy as np
from .benchmark import MODES

def collect(x):
    out={};a=x['rows'];plans=[r['maintenance']['placement'] for r in a if r['maintenance']]
    for m in MODES:
        s=[r['reads'][m]for r in a];aud=[r['rows'][m]for r in x['audits']]
        reads=sum(r['read_ms']for r in s);history=sum(r['history_ms']for r in s);updates=sum(r['updates'].get(m,{}).get('ms',0)+r['updates'].get(m,{}).get('history_ms',0)for r in a)
        plan=sum(r['plan'].get('ms',0)for r in plans)if m=='placement'else 0.
        migrate=sum((r.get('migration')or{}).get('ms',0)+(r.get('migration')or{}).get('history_commit_ms',0)for r in plans)if m=='placement'else 0.
        out[m]=dict(read_ms=reads,history_ms=history,update_ms=updates,plan_ms=plan,migrate_ms=migrate,total_ms=reads+history+updates+plan+migrate,read_p50_p95_p99_ms=list(np.percentile([r['read_ms']for r in s],[50,95,99])),touches_by_segment=[sum(r['reads'][m]['pages_touched']for r in a if r['segment']==j)for j in range(4)],positive=sum(r['positive']for r in s),negative=sum(r['negative']for r in s),audit_positive=sum(r['positive']for r in aud),audit_negative=sum(r['negative']for r in aud),semantic_checks=sum(len(r['semantic'])for r in aud),semantic_max_error=max(q['error']for r in aud for q in r['semantic']),initial_combined=x['initial'][m]['allocation']['combined'],final_combined=x['final'][m]['combined'],final_cache=x['final'][m]['cache'],final_planner=x['final'][m]['planner'],history=x['final'][m]['history'])
    return dict(seed=x['seed'],regime=x['regime'],n=x['n'],workload_sha=x['workload_sha'],cap=x['cap'],batches=len(a),rss_kib=x['rss_kib'],arms=out,migrations=[dict(index=r['index'],**r['maintenance']['placement'])for r in a if r['maintenance']and r['maintenance']['placement'].get('migration')])
if __name__=='__main__':
    p=Path(__file__).parent;held=[collect(x)for f in sorted(p.glob('held_*.json'))for x in json.loads(f.read_text())]
    heaps=[json.loads(f.read_text())for f in sorted(p.glob('heap_*.json'))]
    (p/'SUMMARY.json').write_text(json.dumps(dict(held=held,memory=heaps),indent=2,allow_nan=False)+'\n')
