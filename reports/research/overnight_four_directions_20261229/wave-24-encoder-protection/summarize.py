"""Aggregate actual native encoder restriction replays, no synthetic output scores."""
import json,glob,statistics
from pathlib import Path
def counts(panel):
 out={}
 for mode in ('off','factor'):
  q=[r for r in panel if r['source_mode']==mode]
  known=[r for r in q if r['kind']=='known']; held=[r for r in known if r['context_kind']=='heldout_form'];neg=[r for r in q if r['kind']=='negative']
  out[mode]=dict(known=[sum(r['byte_complete'] for r in known),len(known)],heldout=[sum(r['byte_complete'] for r in held),len(held)],correct_owner=[sum(r['lease_owner']==r['expected_owner'] for r in known),len(known)],negative_owner=sum(r['lease_owner'] is not None for r in neg),negative_spoke=sum(bool(r['decoder'] and r['decoder'][0]!=50256) for r in neg),negative_n=len(neg))
 return out

def summarize(a):
 d=a['training']['encoder_directions']; p=a['training']['encoder_applied']
 return dict(seed=a['seed'],mode=a['mode'],cap=a.get('cap',1.),before=counts(a['before']),after=counts(a['after']),old_lexical=[sum(r['complete'] for r in a['controls']),len(a['controls'])],anchor_rank=a['anchor']['rank'],anchor_rows=a['anchor']['nonzero_rows'],**a['anchor_drift'],mean_norm_ratio=statistics.mean(r['same_norm_ratio'] for r in d),max_actual_direction_ratio=max(r['direction_norm']/r['raw_norm'] for r in d if r['raw_norm']),sum_applied_matrix_norm=sum(r['actual_delta_norm'] for r in p),physical_ticks=a['physical_ticks'],training_ticks=a['training_ticks'],role_training_ticks=a['role_training_ticks'],writer_ticks=a['writer_ticks'],sll=a['sll'],new_sll=len(d),protected_projector_updates=len(a['training']['updates']),verified_owners=a['verified_owners'],public_calls=a['public_calls'],teacher_calls=a['teacher_calls'])
if __name__=='__main__':
 rows=[summarize(json.load(open(f))['result']) for f in sorted(glob.glob('encoder_*.json'))]
 totals={k:sum(r[k] for r in rows) for k in ('physical_ticks','training_ticks','role_training_ticks','writer_ticks','sll','new_sll','protected_projector_updates','verified_owners','public_calls','teacher_calls')}
 Path('summary.json').write_text(json.dumps(dict(runs=rows,totals=totals),indent=2)+'\n')
 ex=[]
 for f in sorted(glob.glob('encoder_*.json')):
  a=json.load(open(f))['result']; r=a['after'][0]
  ex.append(dict(file=f,mode=a['mode'],cap=a.get('cap',1),anchor_drift=a['anchor_drift'],basis_sha=a['anchor']['basis_sha'],first_direction=a['training']['encoder_directions'][0],first_applied=a['training']['encoder_applied'][0],first_known=dict(source=r['source'],expected=r['expected'],decoder=r['decoder'],lease_owner=r['lease_owner'],expected_owner=r['expected_owner'],first_full_logit_sha=r['distributions'][0]['full_logit_sha'])))
 Path('evidence_excerpt.json').write_text(json.dumps(ex,indent=2,ensure_ascii=False)+'\n')
 print(totals)
