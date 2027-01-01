import json
from pathlib import Path
p=Path(__file__).parent
files=lambda glob:[json.loads(f.read_text())for f in sorted(p.glob(glob))]
def summarize(x):
    out={}
    for m,a in x['initial'].items():
        rows=x['phases'];allq=[z for q in rows for z in q['stats'][m]['all']];selq=[z for q in rows for z in q['stats'][m]['selective']];serial=[z for q in rows for z in q['stats'][m]['serial']]
        updates=[q['updates'][m]for q in rows if m in q['updates']];certs=[a['certificate']]+[u['certificate']for u in updates]
        out[m]=dict(build_ms=a['build_ms'],all_ms=sum(z['wall_ms']for z in allq),selective_ms=sum(z['wall_ms']for z in selq),certificate_ms=sum(z['ms']for z in certs),certificate_source_reads=sum(z['source_fact_reads']for z in certs),certificate_reused_pages=sum(z['reused_pages']for z in certs),source_reads_all=sum(z['source_fact_reads']for z in allq),source_reads_selective=sum(z['source_fact_reads']for z in selq),eligible_scores=sum(z['eligible_scores']for z in allq),hidden_scores=sum(z['hidden']for z in selq),unique_metrics=sum(z.get('unique_metric_evaluations',z['eligible_scores'])for z in selq),pages_all=sum(z['decoded_pages']for z in allq),pages_selective=sum(z['decoded_pages']for z in selq),serial_ms=sum(z['wall_ms']for z in serial),serial_pages=sum(z['decoded_pages']for z in serial),serial_proofs=sum(z['source_fact_reads']for z in serial),read_all_ms=sum(q['stats'][m]['read']['all']['wall_ms']for q in rows),read_selective_ms=sum(q['stats'][m]['read']['selective']['wall_ms']for q in rows),read_recovered=sum(q['stats'][m]['read']['recovered']for q in rows),read_missing=sum(q['stats'][m]['read']['missing']for q in rows),update_all_ms=sum(z['total_ms']for z in updates),update_certified_ms=sum(z['certified_total_ms']for z in updates),initial=a['allocation'],final=rows[-1]['stats'][m]['allocation'],max_work=max(z['peak_work']for z in [*allq,*selq]),max_distance_error=max(q['numerical'][m]['max_distance_error']for q in rows),display_ties=sum(q['numerical'][m]['display_ties']for q in rows),budget=sum(q['numerical'][m]['budget']for q in rows))
    return dict(seed=x['seed'],n=x['n'],regime=x['regime'],context_size=x['context_size'],cap=x['cap'],rss_kib=x['rss_kib'],arms=out)
stress=json.loads((p/'stress.json').read_text())
stress['summary']={m:dict(all_ms=sum(r['arms'][m]['all']['wall_ms']for r in stress['rows']),selective_ms=sum(r['arms'][m]['selective']['wall_ms']for r in stress['rows']),certificate_ms=stress['initial'][m]['certificate']['ms']+stress['update'][m]['certificate']['ms'],source_reads_all=sum(r['arms'][m]['all']['source_fact_reads']for r in stress['rows']),source_reads_selective=sum(r['arms'][m]['selective']['source_fact_reads']for r in stress['rows']))for m in stress['final']}
out=dict(held=[summarize(x)for x in files('held_*.json')],dev=[summarize(x)for x in files('dev*.json')],stress=stress,heap=files('heap_*.json'))
(p/'SUMMARY.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
