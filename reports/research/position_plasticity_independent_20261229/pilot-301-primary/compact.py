"""Public compact subset of full local verified aggregate receipts."""
import json,hashlib,sys
from pathlib import Path
p=Path(sys.argv[1]);s=json.loads((p/'summary.json').read_text());e=json.loads((p/'evidence_excerpt.json').read_text())
def group(stage,mode,kind,field):
 return sum(v[field] for k,v in stage.items() if k.startswith(mode+'|'+kind+'|'))
def short(r):
 b,a=r['before'],r['after'];out={k:r[k] for k in ('seed','arm','qualified','source_pin','source_digest','torch_version','raw_sha256','tokens','words','old_free_before','old_free_after','actual_physical_ticks','training_ticks','SLL','verified_owner_instances','public_calls','teacher_calls','anchor_drift','phase_credit','budget','old_acquisition')}
 out['pre_state_sha256']=hashlib.sha256(json.dumps(r['before_state'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
 out['before_after']={mode:{stage:{kind:{f:group(panel,mode,kind,f) for f in ('n','complete','owner_match','negative_head')} for kind in ('known','lexical','negative')} for stage,panel in (('before',b),('after',a))} for mode in ('off','factor')}
 for panel,stage in ((b,'before'),(a,'after')):
  out[stage+'_classification']={mode:{kind:{label:sum(v['wrong'].get(label,0) for k,v in panel.items() if k.startswith(mode+'|'+kind+'|')) for label in ('complete','early_EOS','wrong_non_EOS','late_or_missing_EOS','incomplete_no_EOS','negative_content','negative_no_content','other_wrong')} for kind in ('known','negative')} for mode in ('off','factor')}
 out['heldout_factor_complete']=a['factor|known|heldout_form']['complete']
 out['correct_prefix_factor_content_margins']={k:v['correct_prefix_content_margin_by_pos'] for k,v in a.items() if k.startswith('factor|known|')}
 return out
out={k:v for k,v in s.items() if k!='runs'};out['runs']=[short(r) for r in s['runs']]
(p/'pilot_compact.json').write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
# Every training receipt remains in local evidence; public excerpt uses fixed first SLL
# event of each phase plus predetermined after-query 0/4/6, factor cue only.
rows=[]
for r in e:
 selected=[];seen=set()
 for t in r['training']:
  phase='EOS' if t['target']==50256 else 'onset' if t['pos']==0 else 'continuation'
  if phase not in seen:selected.append(t|{'phase':phase});seen.add(phase)
 rows.append(dict(seed=r['seed'],arm=r['arm'],training=selected,query_receipts=[q for q in r['query_receipts'] if q['stage']=='after' and q['mode']=='factor' and q['case'] in (0,4,6)]))
(p/'pilot_receipts.json').write_text(json.dumps(rows,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
print('compact sizes',(p/'pilot_compact.json').stat().st_size,(p/'pilot_receipts.json').stat().st_size)
