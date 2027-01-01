"""Small inspectable summary for complete retained-M comparison."""
from pathlib import Path
from statistics import median
from collections import Counter
import json

def main():
    loc=Path(__file__).parent;data=json.loads((loc/'results.json').read_text())
    replay=json.loads((loc/'final_guard_replay.json').read_text());modes=list(data[0]['phases'][0]['rows'])
    memory=[json.loads(p.read_text())for p in sorted(loc.glob('heap_*.json'))]
    tight=json.loads((loc/'tight_budget_results.json').read_text())
    controls={}
    for mode in modes:
        rows=[p['rows'][mode]for w in data for p in w['phases']]
        refresh=[p['refresh'][mode]for w in data for p in w['phases'][1:]]
        controls[mode]=dict(positive=sum(r['positive']for r in rows),negative=sum(r['negative']for r in rows),semantic=sum(len(r['semantic'])for r in rows),frames=sum(len(r['frames'])for r in rows),
                            statuses=dict(Counter(s['status']for r in rows for s in r['semantic'])),max_distance_error=max(s['error']for r in rows for s in r['semantic']),
                            read_median={k:median(r['read_median_ms'][k]for r in rows)for k in ('1','4','16')},median_refresh_ms=median(r['total_ms']for r in refresh),
                            refresh_source_checks=sum(r['source_checks']for r in refresh),refresh_verification_checks=sum(r['verified']for r in refresh),refresh_reused=sum(r['reused']for r in refresh),
                            guard_replay=dict(positive=sum(p['rows'][mode]['positive']for p in replay['phases']),negative=sum(p['rows'][mode]['negative']for p in replay['phases']),semantic=sum(len(p['rows'][mode]['semantic'])for p in replay['phases']),frames=sum(len(p['rows'][mode]['frames'])for p in replay['phases'])))
    worlds=[]
    for w in data:
        worlds.append(dict(seed=w['seed'],n=w['n'],regime=w['regime'],cap=w['cap'],initial=w['initial'],
                           phases=[dict(phase=p['phase'],epochs=p['epochs'],generations=p['generations'],source_root=p['source_root'],refresh=p['refresh'],allocation={k:r['allocation']for k,r in p['rows'].items()})for p in w['phases']]))
    summary=dict(controls=controls,worlds=worlds,memory=memory,tight_budget=tight,guard_replay_seed=replay['seed'])
    (loc/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(controls,indent=2))
if __name__=='__main__':main()
