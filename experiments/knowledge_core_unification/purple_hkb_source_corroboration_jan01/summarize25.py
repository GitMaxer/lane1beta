import json,pathlib,statistics,collections
P=pathlib.Path('.')
def load(p):return json.loads(P.joinpath(p).read_bytes())
def med(xs):return statistics.median(xs) if xs else None
W=[(p,load(p)) for p in sorted(P.glob('world-*.json'))];F=[load(p) for p in sorted(P.glob('fresh-*.json'))];P25=load('profile.json');cal=load('calibration.json')
if cal!=load('original/calibration.json'):raise ValueError('development source replay mismatch')
replay=[];allsets=[]
for panel,worlds in [('original',W),('fresh',[(None,w) for w in F])]:
 rows=[]
 for p,w in worlds:
  if p is not None:
   o=load('original/'+str(p))
   for a,b in zip(w['records'],o['records'],strict=True):
    if not(a['wire_sha']==b['wire_sha'] and a['status']==b['status'] and a['asked']==b['asked'] and a['final_support']==b['final_support']):raise ValueError('original held frame changed')
    replay.append(dict(seed=w['seed'],arm=a['arm'],case=a['case'],wire_sha=a['wire_sha']))
  rows.extend(x|dict(seed=w['seed']) for x in w['records'])
 result=[]
 for arm in sorted(set(x['arm'] for x in rows)):
  r=[x for x in rows if x['arm']==arm];steps=[s for x in r for s in x['steps']];profile=[x for x in P25 if x['arm']==arm];clean=[x for x in r if x['kind'] in ('clean','partial')]
  z=dict(arm=arm,trials=len(r),clean_partial_correct=sum(x['correct'] for x in clean),clean_partial_total=len(clean),correct=sum(x['correct'] for x in r),false=sum(x['false'] for x in r),attempts=len(steps),source_writes=sum(s['mutation']['writes'] for s in steps),selector_median_ns=med([x['selection_ns'] for x in r]),selector_ops_median=med([x['selection_ops'] for x in r]),frame_median_ns=med([x['frame_ns'] for x in r]),direct_median_ns=med([x['direct_ns'] for x in r]),write_step_median_ns=med([s['write_ns'] for s in steps]),read_step_median_ns=med([s['source_read_filter_ns'] for s in steps]),wire_median_B=med([x['wire_bytes'] for x in r]),samples_current_receivers=sum(x['proof_ns'] is not None for x in r),per_world={str(seed):dict(correct=sum(x['correct'] for x in r if x['seed']==seed),false=sum(x['false'] for x in r if x['seed']==seed)) for seed in sorted(set(x['seed'] for x in r))},per_kind={k:dict(n=sum(x['kind']==k for x in r),correct=sum(x['correct'] for x in r if x['kind']==k),false=sum(x['false'] for x in r if x['kind']==k),statuses=dict(collections.Counter(x['status'] for x in r if x['kind']==k))) for k in sorted(set(x['kind'] for x in r))},profile={n:{k:med([x[n][k] for x in profile]) for k in ('ns','peak')} for n in ('selection','write','proof','receiver','source_boot')})
  result.append(z);print(panel,arm,z)
 allsets.append(dict(panel=panel,worlds=len(set(x['seed'] for x in rows)),trials=len(rows),arms=result))
P.joinpath('aggregate.json').write_text(json.dumps(dict(calibration_attempts=len(cal['rows']),availability=cal['availability'],original_exact_replay=len(replay),panels=allsets,replay=replay),sort_keys=True,indent=2)+'\n')
