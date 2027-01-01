"""Small summary alongside inspectable final raw and baseline-root panels."""
from pathlib import Path
from statistics import median
from collections import Counter
import json

def main():
    loc=Path(__file__).parent
    data=json.loads((loc/'results.json').read_text())
    baseline=json.loads((loc/'results_full_root.json').read_text())
    final=json.loads((loc/'final_guard_replay.json').read_text())
    memory=[json.loads(p.read_text())for p in sorted(loc.glob('memory_*.json'))]
    modes=('sticky','full','full_context','flat');out={}
    for mode in modes:
        phases=[p for world in data for p in world['phases']]
        rows=[p['rows'][mode]for p in phases];refresh=[p for world in data for p in world['phases'][1:]]
        out[mode]=dict(positive=sum(r['positive']for r in rows),negative=sum(r['negative']for r in rows),semantic_cases=sum(len(r['semantic'])for r in rows),
                       statuses=dict(Counter(x['status']for r in rows for x in r['semantic'])),
                       max_field_error=max(r['max_field_error']for r in rows),max_distance_error=max(x['max_distance_error']for r in rows for x in r['semantic']),
                       read_median={k:median(r['read_median_ms'][k]for r in rows)for k in ('1','4','16')},
                       median_refresh_draft_ms=median(p['metrics']['drafts'][mode]['build_ms']for p in refresh),
                       median_publish_ms=median(p['metrics']['drafts'][mode]['publish_ms']for p in refresh),
                       refresh_stats={k:sum(p['rows'][mode]['stats'].get(k,0)for p in refresh)for k in ('verified','reused','planned','source_checks','scanned','added_slots','removed_slots','root_nodes')},
                       baseline_full_root_nodes=sum(p['rows'][mode]['stats']['root_nodes']for w in baseline for p in w['phases'][1:]),
                       final_guard_replay=dict(positive=sum(p['rows'][mode]['positive']for p in final['phases']),negative=sum(p['rows'][mode]['negative']for p in final['phases']),semantic_cases=sum(len(p['rows'][mode]['semantic'])for p in final['phases'])))
    worlds=[]
    for w in data:
        worlds.append(dict(seed=w['seed'],n=w['n'],regime=w['regime'],cap=w['initial']['cap'],initial=w['initial'],
                           phases=[dict(phase=p['phase'],epoch=p['epoch'],raw_generation=p['authority_generation'],old_epoch=p['old_epoch'],old_raw_generation=p['old_generation'],metrics=p['metrics'],allocation={k:v['allocation']for k,v in p['rows'].items()})for p in w['phases']]))
    summary=dict(controls=out,worlds=worlds,memory=memory,final_guard_replay_seed=final['seed'])
    (loc/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
