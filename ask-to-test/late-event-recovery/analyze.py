"""Recompute native recovery cost, targeted effects, and matched first-decision invariance."""
import collections,gzip,json
from pathlib import Path
p=Path(__file__).parent/'seed131.jsonl.gz'
data={x['stage']:x for x in map(json.loads,gzip.open(p,'rt'))}
assert data['summary']['status']=='completed'
assert data['start']['exact_restored_prior_W_owner']
assert data['start']['prior_failures']==9
rows={cap:{r['key']:r for r in data[f'cap_{cap}']['rows']} for cap in (0,1,2,4)}
base=rows[1]
assert all(data[f'cap_{k}']['exact_restore'] and data[f'cap_{k}']['nonW_exact'] for k in rows)
assert all(set(x)==set(base) for x in rows.values())
def rowstats(x):
    obs=x['observations']
    first=obs[0]
    assert first['pos']==0
    assert x['first_correct']==bool(x['committed_ids'] and x['committed_ids'][0]==x['target'])
    assert x['exact_eos']==(x['committed_ids']==[x['target'],data['start']['eos']] and x['finish']=='learned_eos')
    if first['event']:
        assert first['prefix']==[] and first['mesh_winners']>0
    z={i['pos']:i for i in obs}
    counts=collections.Counter(w['position'] for w in x['physical_windows'])
    frames=collections.Counter()
    events=collections.Counter()
    mesh=collections.Counter()
    for w in x['physical_windows']:
        for f in w['frames']:
            frames[w['position']]+=1
            if f['zonal_spikes']>0:events[w['position']]+=1
            if f['mesh_winners'] is not None and f['mesh_winners']>0:mesh[w['position']]+=1
    return {'physical_ticks':x['ticks'],'finish':x['finish'],'first_correct':x['first_correct'],'exact_eos':x['exact_eos'],
        'committed_ids':x['committed_ids'],'first_event':bool(first['event']),
        'position1_event':bool(z.get(1,{}).get('event')),
        'position1_eos_first':bool(len(x['committed_ids'])>=2 and x['committed_ids'][1]==data['start']['eos']),
        'window_counts':dict(counts),'returned_frames':dict(frames),'eventful_frames':dict(events),'mesh_frames':dict(mesh)}
summ={}
for k,m in rows.items():
    per={}
    for key,x in m.items():
        b=base[key]
        first=x['observations'][0];ref=b['observations'][0]
        u=rowstats(x);u['first_score_equal_cap1']=first['scores']==ref['scores']
        u['first_feature_equal_cap1']=first['feature']['sha']==ref['feature']['sha']
        u['first_query_equal_cap1']=first['query']['sha']==ref['query']['sha']
        u['first_commit_equal_cap1']=x['committed_ids'][:1]==b['committed_ids'][:1]
        u['same_finish_ids_tick_cap1']=(x['committed_ids'],x['finish'],x['ticks'])==(b['committed_ids'],b['finish'],b['ticks'])
        per[key]=u
    groups={}
    for cohort in ('late_failure','success_control'):
        v=[per[key] for key,x in m.items() if x['cohort']==cohort]
        groups[cohort]={'n':len(v),'total_ticks':sum(x['physical_ticks'] for x in v),'finish':dict(collections.Counter(x['finish']for x in v)),
        **{f:sum(x[f]for x in v)for f in ('first_correct','exact_eos','first_event','position1_event','position1_eos_first','first_score_equal_cap1','first_feature_equal_cap1','first_query_equal_cap1','first_commit_equal_cap1','same_finish_ids_tick_cap1')},
        'position1_windows':sum(x['window_counts'].get(1,0)for x in v),'position1_returned_frames':sum(x['returned_frames'].get(1,0)for x in v),
        'position1_zonal_event_frames':sum(x['eventful_frames'].get(1,0)for x in v),'position1_mesh_event_frames':sum(x['mesh_frames'].get(1,0)for x in v)}
    summ[str(k)]={'groups':groups,'rows':per}
print(json.dumps({'source_sha':data['start']['source_sha'],'matched_fit_sha':data['start']['prior_fit_sha'],'caps':summ},indent=2))
