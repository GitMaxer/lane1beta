"""Aggregate completed CPU panels into small readable summaries."""
from pathlib import Path
import json
from statistics import median

def main():
    loc=Path(__file__).parent
    raw=json.loads((loc/'compact_batch_results.json').read_text())
    locality=json.loads((loc/'compact_batch_locality_results.json').read_text())
    sticky_path=loc/'compact_batch_sticky_results.json'
    sticky=json.loads(sticky_path.read_text()) if sticky_path.exists() else []
    memory=[json.loads(p.read_text())for p in sorted(loc.glob('compact_batch_memory_*.json'))]
    summary={}
    for name in raw[0]['phases'][0]['rows']:
        phases=[p for r in raw for p in r['phases']]
        rows=[x for p in phases for x in p['rows'][name]]
        summary[name]=dict(audits=[sum(p['audits'][name][i]for p in phases)for i in (0,1)],scheduled=[sum(x[k]for x in rows)for k in ('positive','negative')],latency={str(size)+':'+kind:median(x['median_ms']for x in rows if x['size']==size and x['kind']==kind)for size in (1,4,16)for kind in ('random','local')},median_p95={str(size)+':'+kind:median(x['p95_ms']for x in rows if x['size']==size and x['kind']==kind)for size in (1,4,16)for kind in ('random','local')})
    locsum=[]
    for world in locality:
        models={}
        for name in ('bucket','context','flat'):
            rows=[p['results'][name]for p in world['phases']]
            models[name]=dict(initial=world['initial'][name],median_refresh_ms=median(x['ms']for x in rows),median_source_checks=median(x['stats']['source_checks']for x in rows),median_scanned=median(x['stats']['scanned']for x in rows),median_reused=median(x['stats']['reused']for x in rows),audit=[sum(x['audit'][i]for x in rows)for i in (0,1)],median_read_full_ms=median(x['read']['ms']for x in rows),last=rows[-1])
        locsum.append(dict(seed=world['seed'],n=world['n'],models=models))
    stickysum=[]
    for world in sticky:
        models={}
        for name in ('sticky','context','flat'):
            rows=[p['results'][name]for p in world['phases']]
            models[name]=dict(initial=world['initial'][name],median_refresh_ms=median(x['ms']for x in rows),median_source_checks=median(x['stats']['source_checks']for x in rows),median_reused=median(x['stats']['reused']for x in rows),audit=[sum(x['audit'][i]for x in rows)for i in (0,1)],median_read_full_ms=median(x['read']['ms']for x in rows),last=rows[-1])
        stickysum.append(dict(seed=world['seed'],n=world['n'],models=models))
    replay=loc/'compact_batch_final_replay.json'
    proof=json.loads(replay.read_text()) if replay.exists() else None
    out=dict(final_guard_replay=dict(seed=proof['seed'],n=proof['n'],audits=[p['audits']for p in proof['phases']])if proof else None,worlds=[dict(seed=w['seed'],n=w['n'],regime=w['regime'],results=w['results'],factors=w['phases'][-1]['factors'])for w in raw],queries=summary,locality=locsum,sticky=stickysum,memory=memory)
    (loc/'compact_batch_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v['latency']for k,v in summary.items()},indent=2))
if __name__=='__main__':main()
