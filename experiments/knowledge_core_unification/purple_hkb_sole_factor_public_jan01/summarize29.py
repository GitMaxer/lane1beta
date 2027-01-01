import json,pathlib,statistics,collections
P=pathlib.Path('.')
def load(p):return json.loads(P.joinpath(p).read_bytes())
def med(xs):return statistics.median(xs) if xs else None
W=[load(p) for p in sorted(P.glob('world-*.json'))];F=[load(p) for p in sorted(P.glob('final-*.json'))]
orig={(w['meta']['seed'],w['meta']['mode'],p['phase']):p for w in W for p in w['phases']}
final={(w['seed'],w['mode'],p['phase']):p for w in F for p in w['phases']}
rows=[];verified=[];cross=0
for (seed,mode,phase),p in orig.items():
 ff=final[seed,mode,phase]
 if p['manifest_sha']!=ff['manifest_sha'] or p['source_roster_sha']!=ff['source_roster_sha'] or p['state']!=ff['state']:raise ValueError('external source sync replay state mismatch')
 for a,b in zip(p['queries'],ff['rows'],strict=True):
  if a['frame_sha']!=b['sha'] or a['sem']['status']!=b['status']:raise ValueError('optimized public frame replay mismatch')
  rows.append(a|dict(seed=seed,mode=mode,phase=phase));verified.append(b|dict(seed=seed,mode=mode,phase=phase))
 if mode!='raw':
  raw=orig[seed,'raw',phase]
  if p['source_roster_sha']!=raw['source_roster_sha'] or p['source_journal_sha']!=raw['source_journal_sha'] or p['state'][0]!=raw['state'][0]:raise ValueError('cross carrier current source mismatch')
  for a,b in zip(p['queries'],raw['queries'],strict=True):
   if a['sem']!=b['sem']:raise ValueError('cross carrier public semantic mismatch')
   cross+=1
 if mode=='persistent':
  compact=orig[seed,'compact',phase]
  if p['state']!=compact['state'] or p['manifest_sha']==compact['manifest_sha']:raise ValueError('persistent/stock compact authority mismatch')
groups=[]
for mode in ('raw','flat','compact','persistent'):
 x=[q for q in rows if q['mode']==mode];y=[q for q in verified if q['mode']==mode];ps=[p for (seed,m,phase),p in orig.items() if m==mode];fs=[p for (seed,m,phase),p in final.items() if m==mode];legacy=[q for q in x if q['legacy'] is not None];pend=[p['pending'] for p in ps if p['pending'] is not None]
 groups.append(dict(mode=mode,n=len(x),expected=sum(q['truth'] is not None for q in x),correct=sum(q['correct'] for q in x),false=sum(q['false'] for q in x),legacy=dict(n=len(legacy),statuses=dict(collections.Counter(q['legacy']['status'] for q in legacy)),verified=sum(q['legacy']['verified'] for q in legacy)),median_original={k:med([q[k] for q in x]) for k in ('prep_ns','dense_ns','stripe_ns','flat_ns','public_ns','receiver_ns')},median_optimized_public_ns=med([q['public_ns'] for q in y]),median_original_accepted_ns=med([q['public_ns'] for q in x if q['sem']['status']=='candidate_only']),median_optimized_accepted_ns=med([q['public_ns'] for q in y if q['status']=='candidate_only']),median_external_sync_ns=med([p['sync_ns'] for p in fs if p['sync_ns']]),median_external_full_ns=med([p['full_ns'] for p in fs if p['sync_ns']]),median_original_follow_ns=med([p['follow_ns'] for p in ps if p['follow_ns']]),median_original_full_ns=med([p['full_boot_ns'] for p in ps if p['follow_ns']]),pending_cases=len(pend),pending_median_ns=med([p['pending_ns'] for p in pend]),pending_refs=[p['pending_numeric_refs'] for p in pend],per_world={str(seed):dict(final_memory=orig[seed,mode,'same_cas_aba']['memory'],initial_memory=orig[seed,mode,'initial']['memory'],refreshed={phase:orig[seed,mode,phase]['delta'] for phase in ('new_combo','new_identity','local_revision','weak_competitor','revoke_competitor','revoke_combo','same_cas_aba')}) for seed in sorted(set(q['seed'] for q in x))}))
summary=dict(frames=len(rows),exact_optimized_external_replay=len(verified),cross_carrier_semantic_pairs=cross,expected=sum(q['truth'] is not None for q in rows),correct=sum(q['correct'] for q in rows),false=sum(q['false'] for q in rows),actual_pending_cases=sum(p['pending'] is not None for p in orig.values()),external_CAS_cases=sum(p['sync'] is not None for p in final.values()),external_replayed_source=sum(p['source_replayed'] for p in final.values()),status=dict(collections.Counter(q['sem']['status'] for q in rows)),arms=groups)
P.joinpath('aggregate.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
print('TOTAL',summary['frames'],summary['exact_optimized_external_replay'],summary['cross_carrier_semantic_pairs'],summary['expected'],summary['correct'],summary['false'],summary['actual_pending_cases'],summary['external_CAS_cases'],summary['external_replayed_source'],summary['status'])
for g in groups:
 print(g['mode'],g['expected'],g['correct'],g['false'],g['median_original'],g['median_optimized_public_ns'],g['median_original_accepted_ns'],g['median_optimized_accepted_ns'],g['median_external_sync_ns'],g['median_external_full_ns'],g['pending_cases'],g['legacy'],g['per_world']['79109']['final_memory'])
