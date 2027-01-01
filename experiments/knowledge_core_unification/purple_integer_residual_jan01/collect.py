import json
from pathlib import Path
import numpy as np
p=Path(__file__).parent
files=lambda glob:[json.loads(f.read_text())for f in sorted(p.glob(glob))]
def summarize(xs):
    out=[]
    for x in xs:
        arms={}
        for m,a in x['initial'].items():
            rs=[z['rows'][m]for z in x['phases']];up=[z['updates'][m]for z in x['phases']if m in z['updates']]
            arms[m]=dict(initial=a,final=rs[-1]['allocation'],positive=sum(r['positive']for r in rs),negative=sum(r['negative']for r in rs),scheduled_positive=sum(r['scheduled_positive']for r in rs),scheduled_negative=sum(r['scheduled_negative']for r in rs),audit_ms=sum(r['audit_ms']for r in rs),update_ms=sum(u['total_ms']for u in up),retained_pages=[u['retained_pages']for u in up],verified=[u['metrics']['verification_fact_reads']for u in up],max_score_error=max(r['score_error']for r in rs))
        out.append(dict(seed=x['seed'],n=x['n'],regime=x['regime'],cap=x['cap'],rss_kib=x['rss_kib'],arms=arms,compatibility=[z['compatibility']for z in x['phases']]))
    return out
stress=json.loads((p/'stress.json').read_text())
stress['summary']={m:dict(total_ms=sum(r[m]['ms']for r in stress['rows']),p95_ms=float(np.percentile([r[m]['ms']for r in stress['rows']],95)),p99_ms=float(np.percentile([r[m]['ms']for r in stress['rows']],99)),update_ms=sum(z[m]['total_ms']for z in stress['updates']))for m in stress['final']}
out=dict(plain=summarize(files('held_*.json')),fast=summarize(files('fast_held_*.json')),adversarial=files('adversarial_*.json'),memory=files('heap_*.json'),stress=stress)
(p/'SUMMARY.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
