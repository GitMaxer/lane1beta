"""Recount actual P249 immutable receipts; no new native simulation."""
import json
from pathlib import Path
from collections import Counter
SEEDS=(11831,11839,11863,11867,11887,11897)
def fate(r):
    if r['free_correct']:return 'exact'
    if r['free_eos'] and not r['free_ids']:return 'premature_eos'
    if r['finish']=='no_mesh_event' and not r['free_ids']:return 'eventless_onset'
    if r['free_ids']==r['target'] and not r['free_eos']:return 'correct_content_no_eos'
    if r['free_ids'] and r['free_ids']!=r['target']:return 'wrong_content'
    return 'other'
def run():
    base=Path(__file__).parent.parent/'purple_vsa2_native_qualification_p249';out={}
    total=Counter()
    for seed in SEEDS:
        s=json.loads((base/f'p249-{seed}.json').read_text())['seeds'][str(seed)]
        for e in s['evaluations']:
            rows=[r for g in e['groups'].values() for r in g];wave=e['wave'];k=str(wave);counts=out.setdefault(k,Counter())
            for r in rows:
                t=r['teacher'];f=fate(r);counts[f]+=1;counts['teacher_eventful']+=bool(t.get('event'));counts['teacher_rank_le3']+=bool(t.get('event') and t.get('target_rank') is not None and t['target_rank']<=3);counts['teacher_top1']+=bool(t.get('top1'));total[f]+=1;total['teacher_eventful']+=bool(t.get('event'));total['teacher_rank_le3']+=bool(t.get('event') and t.get('target_rank') is not None and t['target_rank']<=3);total['teacher_top1']+=bool(t.get('top1'))
    return dict(by_wave={k:dict(v) for k,v in out.items()},total=dict(total))
if __name__=='__main__':print(json.dumps(run(),indent=2,sort_keys=True))
