import json,pathlib,statistics,collections
P=pathlib.Path('.')
def load(p):return json.loads(P.joinpath(p).read_bytes())
def med(xs):return statistics.median(xs) if xs else None
W=[load(p) for p in sorted(P.glob('world-*.json'))];F=[load(p) for p in sorted(P.glob('verified-final-*.json'))];H=[load(p) for p in sorted(P.glob('hardened/final-*.json'))]
rows=[];ph=[]
for w in W:
 for p in w['phases']:
  ph.append(p|dict(seed=w['meta']['seed'],width=w['meta']['width']))
  rows.extend(q|dict(seed=w['meta']['seed'],phase=p['phase']) for q in p['queries'])
final={(w['seed'],p['phase']):p for w in F for p in w['phases']};hard={(w['seed'],p['phase']):p for w in H for p in w['phases']};tele={(p['seed'],p['phase']):p for p in load('numeric-reuse-telemetry.json')}
replay=[]
for p in ph:
 f=final[p['seed'],p['phase']];h=hard[p['seed'],p['phase']]
 if f['manifest_sha']!=p['manifest_sha'] or h['manifest_sha']!=p['manifest_sha']:raise ValueError('manifest replay mismatch')
 for a,b,c in zip(p['queries'],f['rows'],h['rows'],strict=True):
  if not(a['frame_sha']==b['sha']==c['sha'] and a['status']==b['status']==c['status']):raise ValueError('frame replay mismatch')
  replay.append(dict(seed=p['seed'],phase=p['phase'],kind=a['kind'],sha=a['frame_sha']))
groups=[]
for seed in sorted(set(q['seed'] for q in rows)):
 x=[q for q in rows if q['seed']==seed];ps=sorted((p for p in ph if p['seed']==seed),key=lambda p:p['state'][0]);last=ps[-1];f=final[seed,last['phase']];qcost={k:med([q[k] for q in x]) for k in ('prep_ns','stripe_ns','dense_ns','flat_ns','active_ns','source_adjudicate_ns')};updates=[]
 for p in ps:
  ff=final[seed,p['phase']]
  updates.append(dict(phase=p['phase'],original_delta=p['delta'],original_logical=p['footprint'],original_update_ns=p['update_ns'],original_follow_ns=p['follow_ns'],original_full_ns=p['full_boot_ns'],final_update_ns=ff['update_ns'],final_follow_ns=ff['follow_ns'],final_full_ns=ff['full_ns'],actual_heap=ff['memory'],numeric_reuse=tele[seed,p['phase']]['follower']['numeric_reuse'] if (seed,p['phase']) in tele else None))
 groups.append(dict(seed=seed,width=last['width'],expected=sum(q['truth'] is not None for q in x),correct=sum(q['correct'] for q in x),false=sum(q['false'] for q in x),active_false=sum(q['active_false'] for q in x),query_times=qcost,final_footprint=last['footprint'],final_heap=f['memory'],updates=updates))
bad=[dict(seed=x['seed'],phase=x['phase'],kind=x['kind'],candidate=x['active_candidate']) for x in rows if x['active_false']]
stock=[r for r in rows if r['stock'] is not None]
summary=dict(queries=len(rows),expected_positive=sum(x['truth'] is not None for x in rows),correct=sum(x['correct'] for x in rows),false=sum(x['false'] for x in rows),exact_replay=len(replay),original_status=dict(collections.Counter(x['status'] for x in rows)),active_false_cases=bad,stock=dict(n=len(stock),correct=sum(x['stock']['candidate'] is not None and x['stock']['candidate']==x['truth'] for x in stock),false=sum(x['stock']['candidate'] is not None and x['stock']['candidate']!=x['truth'] for x in stock)),median_times={k:med([q[k] for q in rows]) for k in ('prep_ns','stripe_ns','dense_ns','flat_ns','active_ns','source_adjudicate_ns')},median_query_heap={k:med([q['heap'][k] for q in rows if q['heap'] is not None]) for k in ('stripe','dense','flat','active')},median_final_admit_ns=med([q['admit_ns'] for w in F for p in w['phases'] for q in p['rows']]),median_final_follow_ns=med([p['follow_ns'] for w in F for p in w['phases'] if p['follow_ns'] is not None]),median_final_full_ns=med([p['full_ns'] for w in F for p in w['phases'] if p['follow_ns'] is not None]),worlds=groups,replay=replay)
P.joinpath('aggregate.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
print('TOTAL',summary['queries'],summary['expected_positive'],summary['correct'],summary['false'],summary['exact_replay'],summary['stock'],summary['median_times'],summary['median_query_heap'],summary['median_final_admit_ns'],summary['median_final_follow_ns'],summary['median_final_full_ns'])
for g in groups:
 print(g['seed'],g['width'],g['correct'],g['false'],g['active_false'],g['final_footprint'],g['final_heap'],g['query_times'])
 for p in g['updates']:print(' ',p['phase'],p['numeric_reuse'],p['final_follow_ns'],p['final_full_ns'])
