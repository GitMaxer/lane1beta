import json,pathlib,statistics,collections
P=pathlib.Path('.')
def load(p):return json.loads(P.joinpath(p).read_bytes())
def med(xs):return statistics.median(xs) if xs else None
W=[load(p) for p in sorted(P.glob('world-*.json'))];C=load('separation-certificates.json');F=load('profile.json') if P.joinpath('profile.json').exists() else []
cal=load('calibration.json');origcal=load('original/calibration.json')
if cal!=origcal:raise ValueError('calibration replay mismatch')
allr=[];replay=[]
for w in W:
 o=load('original/world-'+str(w['seed'])+'.json')
 for a,b in zip(w['records'],o['records'],strict=True):
  if not (a['wire_sha']==b['wire_sha'] and a['asked']==b['asked'] and a['status']==b['status'] and a['final_support']==b['final_support']):raise ValueError('held replay mismatch')
  replay.append(dict(seed=w['seed'],arm=a['arm'],case=a['case'],sha=a['wire_sha']))
  allr.append(a|dict(seed=w['seed']))
out=[]
for arm in ('uniform','calibrated','static','lookahead','all'):
 r=[x for x in allr if x['arm']==arm and x['kind']!='misinformation'];m=[x for x in allr if x['arm']==arm and x['kind']=='misinformation'];c=[z['certificate'] for z in C if z['arm']==arm and z['kind']!='misinformation' and z['certificate']['support_count']>1];f=[x for x in F if x['arm']==arm]
 steps=[s for x in r for s in x['steps']]
 z=dict(arm=arm,trusted_trials=len(r),trusted_single=sum(len(x['truth'])==1 for x in r),correct=sum(x['correct'] for x in r),false=sum(x['false'] for x in r),unknown=sum(x['kind']=='unknown' for x in r),mixed=sum(x['kind']=='mixed' for x in r),outcomes=dict(collections.Counter(x['status'] for x in r)),observation_attempts=sum(len(x['asked']) for x in r),source_writes=sum(s['mutation']['writes'] for s in steps),false_misinformation=sum(x['false'] for x in m),selector_median_ns=med([x['selection_ns'] for x in r]),selector_ops_median=med([x['selection_ops'] for x in r]),proof_median_ns=med([x['frame_ns'] for x in r]),direct_baseline_median_ns=med([x['direct_ns'] for x in r]),receiver_median_ns=med([x['proof_ns'] for x in r if x['proof_ns'] is not None]),write_step_median_ns=med([s['write_ns'] for s in steps]),read_step_median_ns=med([s['source_read_filter_ns'] for s in steps]),wire_median_B=med([x['wire_bytes'] for x in r]),remaining_median=med([x['remaining'] for x in r]),ambiguous_trials=len(c),some_irreducible=sum(x['irreducible_if_all_remaining_qualified']>0 for x in c),all_irreducible=sum(x['irreducible_if_all_remaining_qualified']==x['support_count'] for x in c),per_world={str(seed):dict(correct=sum(x['correct'] for x in r if x['seed']==seed),false=sum(x['false'] for x in r if x['seed']==seed),attempts=sum(len(x['asked']) for x in r if x['seed']==seed)) for seed in sorted(set(x['seed'] for x in r))},profile={n:{k:med([x[n][k] for x in f]) for k in ('ns','peak')} for n in ('selection','write','proof','receiver','source_boot')} if f else {})
 out.append(z);print(arm,z)
result=dict(avail=cal['availability'],worlds=len(W),trials=len(allr),calibration_rows=len(cal['rows']),replay_count=len(replay),sampled_current_receivers=sum(x['proof_ns'] is not None for x in allr),separation_certificate_count=len(C),arms=out,replay=replay)
P.joinpath('aggregate.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
