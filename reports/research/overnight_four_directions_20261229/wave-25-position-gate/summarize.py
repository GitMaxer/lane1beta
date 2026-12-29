"""Aggregate actual native position-specific writer replays."""
import json,glob,statistics,collections
from pathlib import Path
def counts(panel):
 out={}
 for mode in ('off','factor'):
  q=[r for r in panel if r['source_mode']==mode];known=[r for r in q if r['kind']=='known'];held=[r for r in known if r['context_kind']=='heldout_form'];neg=[r for r in q if r['kind']=='negative']
  out[mode]=dict(known=[sum(r['byte_complete'] for r in known),len(known)],heldout=[sum(r['byte_complete'] for r in held),len(held)],correct_owner=[sum(r['lease_owner']==r['expected_owner'] for r in known),len(known)],negative_owner=sum(r['lease_owner'] is not None for r in neg),negative_spoke=sum(bool(r['decoder'] and r['decoder'][0]!=50256) for r in neg),negative_n=len(neg))
 return out

def summarize(a):
 d=a['training']['encoder_directions'];p=a['training']['encoder_applied'];u=a['training']['updates'];n=a['training']['native_learning']
 assert all(x['tick']==y['tick']==z['clock'] for x,y,z in zip(d,p,u))
 return dict(seed=a['seed'],mode=a['mode'],before=counts(a['before']),after=counts(a['after']),old_lexical=[sum(r['complete'] for r in a['controls']),len(a['controls'])],**a['anchor_drift'],admitted_requests=sum(x['admitted'] for x in d),native_actual_nonzero=sum(x['actual_delta_norm']>0 for x in p),admitted_by_position=dict(collections.Counter(z['pos'] for x,z in zip(d,u) if x['admitted'])),scored_by_position=dict(collections.Counter(z['pos'] for z in u)),sum_applied_matrix_norm=sum(r['actual_delta_norm'] for r in p),physical_ticks=a['physical_ticks'],training_ticks=a['training_ticks'],role_training_ticks=a['role_training_ticks'],writer_ticks=a['writer_ticks'],sll=a['sll'],new_sll=len(d),protected_projector_updates=len(u),verified_owners=a['verified_owners'],public_calls=a['public_calls'],teacher_calls=a['teacher_calls'])
if __name__=='__main__':
 rows=[summarize(json.load(open(f))['result']) for f in sorted(glob.glob('position_*.json'))]
 totals={k:sum(r[k] for r in rows) for k in ('physical_ticks','training_ticks','role_training_ticks','writer_ticks','sll','new_sll','protected_projector_updates','verified_owners','public_calls','teacher_calls','admitted_requests','native_actual_nonzero')}
 Path('summary.json').write_text(json.dumps(dict(runs=rows,totals=totals),indent=2)+'\n')
 ex=[]
 for f in sorted(glob.glob('position_*.json')):
  a=json.load(open(f))['result'];t=a['training'];q=a['after'][0]
  ex.append(dict(file=f,mode=a['mode'],anchor_drift=a['anchor_drift'],first_lesson_writer=[dict(direction=x,applied=y,protected_W_receipt=z['direction_sha'],native_pos=z['pos']) for x,y,z in zip(t['encoder_directions'][:3],t['encoder_applied'][:3],t['updates'][:3])],first_known=dict(source=q['source'],expected=q['expected'],decoder=q['decoder'],lease_owner=q['lease_owner'],expected_owner=q['expected_owner'],first_full_logit_sha=q['distributions'][0]['full_logit_sha'])))
 Path('evidence_excerpt.json').write_text(json.dumps(ex,indent=2,ensure_ascii=False)+'\n')
 print(totals)
