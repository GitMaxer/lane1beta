from pathlib import Path
from collections import Counter
import json
import numpy as np
D=Path(__file__).parent
MODES=('context','v4','bounded2','bounded3','flat')
def quantiles(values):
    if not values:return {}
    return dict(p50=float(np.percentile(values,50)),p95=float(np.percentile(values,95)),p99=float(np.percentile(values,99)),maximum=max(values),sum=sum(values))
def summarize(w):
    out={}
    for mode in MODES:
        rows=[p['rows'][mode]for p in w['phases']if mode in p['rows']];ok=[r for r in rows if r['status']!='terminal_pending'];local=[r for r in ok if not r.get('auto_global')and not r.get('explicit_rebuild')];pending=[r for r in rows if r['status']!='current']
        if not rows:continue
        labels=[p['label']for p in w['phases']if mode in p['rows']];counts=Counter(l.split('-',1)[1]for l in labels)
        out[mode]=dict(transactions=len(rows),admissions=len(ok),source_labels=dict(counts),status=dict(Counter(r['status']for r in rows)),reasons=dict(Counter(r['reason']for r in pending)),terminal_reason=rows[-1].get('recovery_reason'),normal_ms=quantiles([r['normal_ms']for r in rows]),total_ms=quantiles([r['total_ms']for r in rows]),commit_ms=quantiles([r['commit_ms']for r in rows]),pending_recovery_ms=quantiles([r['recovery_ms']for r in pending]),pending_decision_ms=quantiles([r['normal_ms']for r in pending]),auto_global=sum(r.get('auto_global',False)for r in ok),explicit_rebuild=sum(r.get('explicit_rebuild',False)for r in ok),absorbed=sum(r.get('absorbed',0)for r in ok),positive=sum(r.get('audit_positive',0)for r in rows),negative=sum(r.get('audit_negative',0)for r in rows),full_audits=sum(r.get('full_audit',False)for r in ok),source_checks=sum(r.get('plan',{}).get('source_checks',0)for r in ok),local_unchanged=sum(r['unchanged']for r in local),local_reused=sum(r['reused']for r in local),max_local_checks=max((r['local_checks']or 0 for r in rows),default=0),max_local_source_checks=max((r.get('plan',{}).get('source_checks',0)for r in local),default=0),peak_combined=max((r.get('combined',0)for r in ok),default=0),peak_raw=max((r.get('raw_cost',0)for r in ok),default=0),terminal=rows[-1]if rows[-1]['status']=='terminal_pending'else None)
    return dict(seed=w['seed'],n=w['n'],regime=w['regime'],complete=w['complete'],phases=len(w['phases']),elapsed_s=w['elapsed_s'],caps={k:v for k,v in w['caps'].items()if k!='roots'},preregister_sha=w['preregister_sha'],initial=w['initial'],rows=out)
if __name__=='__main__':
    result=dict(panels=[summarize(json.loads(p.read_text()))for p in sorted(D.glob('held_*.json'))],triples={p.stem:json.loads(p.read_text())for p in sorted(D.glob('triple_results*.json'))},terminal_diagnostics=[json.loads(p.read_text())for p in sorted(D.glob('terminal_recovery_*.json'))]);(D/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
