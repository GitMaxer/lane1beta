"""Small summary alongside complete final raw Walsh panels."""
from pathlib import Path
from statistics import median
from collections import Counter
import json

def main():
    loc=Path(__file__).parent;data=json.loads((loc/'results.json').read_text());modes=list(data[0]['phases'][0]['rows'])
    precision=json.loads((loc/'precision_results.json').read_text());rank=json.loads((loc/'rank_cache_results.json').read_text())
    memory=[json.loads(p.read_text())for p in sorted(loc.glob('memory_*.json'))]
    summary={}
    for mode in modes:
        rows=[p['rows'][mode]for w in data for p in w['phases']]
        summary[mode]=dict(positive=sum(r['positive']for r in rows),negative=sum(r['negative']for r in rows),scheduled=sum(r['scheduled']for r in rows),
                           semantic=sum(len(r['semantic'])for r in rows),statuses=dict(Counter(x['status']for r in rows for x in r['semantic'])),
                           max_reference_error=max(r['max_field_parity_error']for r in rows),max_distance_error=max(x['error']for r in rows for x in r['semantic']),
                           median={k:median(r['times'][k]['median_ms']for r in rows)for k in rows[0]['times']})
    worlds=[]
    for w in data:
        out={}
        for mode in modes:
            rows=[p['rows'][mode]for p in w['phases']]
            out[mode]=dict(median={k:median(r['times'][k]['median_ms']for r in rows)for k in rows[0]['times']},audit_median_ms=median(r['audit_ms']for r in rows),last_cache=rows[-1]['cache_after'])
        worlds.append(dict(seed=w['seed'],n=w['n'],regime=w['regime'],build=w['build'],initial_layout=w['phases'][0]['layouts'],controls=out,
                           strict_work={k:sum(p['controls']['strict_work'][k]for p in w['phases'])for k in ('recovered','refused','negative')}))
    layouts=[r for w in precision for r in w['results']]
    rows=[r for l in layouts for r in l.get('rows',[])];ad=[r for r in rows if r['source_admission']=='admitted']
    precision_summary=dict(layouts=len(layouts),raw_refused=sum(l['raw_refused']for l in layouts),codec_attempts=len(rows),codec_admitted=len(ad),
                           strict_2m_work=dict(Counter(r['strict_2m_work']for r in ad)),
                           max_gram=max(l['errors']['gram']for l in layouts if not l['raw_refused']),
                           modes={k:dict(max_reference_error=max(r['checks'][k]['max_reference_error']for r in ad),max_source_error=max(r['checks'][k]['max_source_error']for r in ad),fallbacks=sum(r['checks'][k]['delta'].get('fallbacks',0)for r in ad),parity_checks=sum(r['checks'][k]['delta'].get('parity_checks',0)for r in ad))for k in ad[0]['checks']})
    rank_summary=[]
    for w in rank:
        controls={}
        for mode in w['phases'][0]['rows']:
            rows=[p['rows'][mode]for p in w['phases']]
            controls[mode]=dict(positive=sum(r['positive']for r in rows),negative=sum(r['negative']for r in rows),median16=median(r['median']['16']for r in rows),last_cache=rows[-1]['after'])
        rank_summary.append(dict(seed=w['seed'],n=w['n'],regime=w['regime'],controls=controls))
    result=dict(controls=summary,worlds=worlds,precision=precision_summary,rank_cache=rank_summary,memory=memory)
    (loc/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
