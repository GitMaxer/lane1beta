"""Remote local paired comparison: data reduction, not reconstructed native trajectories."""
import json,hashlib

def reduce_pair(raw):
 n=list(map(json.loads,raw.decode().splitlines()));a={d:[z for z in n if z['device']==d]for d in ('cpu','cuda')};out={'format':'actual-paired-native-compact-v1','full_raw_sha256':hashlib.sha256(raw).hexdigest(),'full_raw_bytes':len(raw),'full_raw_rows':len(n)}
 out['start']={d:next((z for z in rr if z['stage']=='start'),None)for d,rr in a.items()};out['initial']={d:next((z for z in rr if z['stage']=='initial_move'),None)for d,rr in a.items()};out['training']={d:[z for z in rr if z['stage']=='train']for d,rr in a.items()};out['terminal']={d:[z for z in rr if z['stage']=='summary']for d,rr in a.items()};out['failures']=[z for z in n if z['stage']=='train_failure'];out['device_patches']=[z for z in n if z['stage']in ('patch','salience_boundary','post_imprint_devices')]
 l={d:{z['learn_i']:z for z in rr if z['stage']=='learn'}for d,rr in a.items()};w={d:{z['learn_i']:z for z in rr if z['stage']=='projector'}for d,rr in a.items()};out['native_learn_calls']={d:len(rr)for d,rr in l.items()};out['projector_calls']={d:len(rr)for d,rr in w.items()};out['unmatched_learn_ordinals']={d:sorted(set(l[d])-set(l['cuda'if d=='cpu'else 'cpu']))for d in a}
 comparison=[]
 for i in sorted(set(l['cpu'])&set(l['cuda'])):
  x,y=l['cpu'][i],l['cuda'][i];same=x['target']==y['target'] and x['wave']==y['wave'];row={'i':i,'wave':x['wave'],'targets':[x['target'],y['target']],'qualified':same,'frames_exact':x['frames']==y['frames']if same else None,'same_update':x['updated']==y['updated']if same else None,'same_teacher_winner':x['predicted_before_update']==y['predicted_before_update']if same else None,'projector_both':i in w['cpu'] and i in w['cuda']}
  if same and row['projector_both']:
   x,y=w['cpu'][i],w['cuda'][i];row.update(W_before_exact=x['W_before']==y['W_before'],W_after_exact=x['W_after']==y['W_after'],feature_exact=x['feature_sha']==y['feature_sha'],error_exact=x['error_sha']==y['error_sha'],max_feature_delta=max(abs(a-b)for a,b in zip(x['feature'],y['feature']))if x['feature']is not None and y['feature']is not None else None,gain_same=x['gain']==y['gain'],optimizer_same=x['optimizer']==y['optimizer'])
  comparison.append(row)
 out['comparisons']=comparison
 first={k:next((r['i']for r in comparison if r.get(k) is False),None)for k in ('frames_exact','same_update','same_teacher_winner','W_before_exact','W_after_exact','feature_exact','error_exact','gain_same','optimizer_same')};out['first_differences']=first
 # Retain exact actual source rows for all first differences, plus first common learn.
 keep={r for r in first.values()if r is not None};keep.add(min(set(l['cpu'])&set(l['cuda']),default=1));selected={}
 for i in sorted(keep):
  selected[str(i)]={d:{'learn':l[d].get(i),'projector':w[d].get(i)}for d in a}
 # Full numeric feature values were bounded to first four ordinals in source.
 # Only retain those of first qualifying feature difference, if present; remaining exact hashes + norms persist.
 for i,pair in selected.items():
  if int(i)!=first['feature_exact']:
   for cell in pair.values():
    if cell['projector']is not None:cell['projector']=dict(cell['projector'],feature=None)
 out['selected_actual_receipts']=selected
 return out
