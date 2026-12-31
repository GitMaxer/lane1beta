"""Audit completed training receipts only after deadline interruption; no outcome."""
import json,sys,statistics
from pathlib import Path
from verify_phase_acquisition import verify_feature,check_lesson
x=json.loads(Path(sys.argv[1]).read_text());a=x['arms']['phase_balanced'];assert x['status']!='complete' and not a['evaluations']
rows=[];n=0
for l in a['lessons']:
 n+=check_lesson(l)
 for w in l['witnesses']:verify_feature(w)
 for c in l['credit']:
  v=c['local']
  if v is None:continue
  verify_feature(v);q=v['certificate'];assert q['protected_score_move']<=4e-6
  if q['phase']=='content' and not q.get('excluded'):
   s=next(w for w in l['witnesses']if w['source']==q['balanced_source']);assert s['context']==q['source_context']and s['feature_sha']==q['balanced_feature_sha']and q['balanced_live_support']>0
   rows.append(dict(source=l['sid'],wave=l['wave'],original_free=q['projected_live_support'],balanced_free=q['balanced_live_support'],max_protected_score_move=q['protected_score_move'],teacher_pre_margin=v['pre_margin'],teacher_post_margin=v['post_margin']))
v=dict(status='partial_training_only',seed=x['seed'],native_scored=n,train_ticks=sum(l['ticks']for l in a['lessons']),witness_ticks=sum(l['witness_ticks']for l in a['lessons']),content_receipts=len(rows),positive_balanced=sum(r['balanced_free']>0 for r in rows),original_nonpositive=sum(r['original_free']<=0 for r in rows),median_original_free=statistics.median(r['original_free']for r in rows),median_balanced_free=statistics.median(r['balanced_free']for r in rows),max_protected_score_move=max(c['local']['certificate']['protected_score_move']for l in a['lessons']for c in l['credit']if c['local']),root_restored=a.get('root_restored',False),final_evaluation_complete=False,rows=rows)
print(json.dumps(v,indent=2))
