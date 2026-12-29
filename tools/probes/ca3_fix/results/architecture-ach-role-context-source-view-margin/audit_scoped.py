"""Guard-bounded scope: count only complete restored context panels and complete teacher modes."""
import json,sys,collections
from pathlib import Path
w=Path(sys.argv[1]);tag='2273-context';n=list(map(json.loads,(w/f'{tag}-main.jsonl').open()));guard=(w/f'{tag}-guard.log').read_text();assert 'exit -15'in guard or 'exit -9'in guard or ('exit 0'in guard and n[-1]['status']=='complete')
h=next(z for z in n if z['stage']=='historical_gate');assert h['raw_exact']==h['n']==24 and all(h[k] for k in ('W_exact','bank_exact','clock_exact'));assert next(z for z in n if z['stage']=='initial_gate')['exact']
tr=[z for z in n if z['stage']=='train'];assert len(tr)==8
aug=next(z for z in n if z['stage']=='source_augmentation');assert {x['prompt'] for x in n[0]['cases']}.isdisjoint({x['prompt'] for x in aug['cases']})
rr=[z for z in n if z['stage']=='free'];restored={(z['label'],z['ctx']) for z in n if z['stage']=='state_restore' and z['exact']};assert all(z['exact'] for z in n if z['stage']=='state_restore')
base=[z for z in rr if z['label']=='after_training'];extra=[z for z in rr if z['label']=='extra_before'];assert len(base)==24 and len(extra)==8
assert all((lab,ctx) in restored for lab in ('after_training','extra_before','fit_dual_margin') for ctx in (0,1))
train=[z for z in base+extra if z['row']['split']=='train'];assert len(train)==16 and all(z['first_read']['eventful'] and z['first_read']['full_dot_error']<1e-5 for z in train)
stop=[z for z in n if z['stage']=='teacher_stop'];assert len(stop)==16 and {z['case']for z in stop}=={z['case']for z in train} and all(z['exact_owner'] and len(z['rows'])==1 and z['rows'][0]['eventful'] and z['rows'][0]['dot_error']<1e-5 for z in stop) and sum(z['stage']=='teacher_context_restore'and z['exact'] for z in n)==2
g=next(z for z in n if z['stage']=='fit_gate');assert g['qualified'] and g['chosen_floor'] is not None
fs={z['mode']:z for z in n if z['stage']=='fit'};assert set(fs)=={'dual_margin','norm_sham'} and max(abs(x-y)for x,y in zip(fs['dual_margin']['actual_norms'],fs['norm_sham']['actual_norms']))<1e-5 and min(fs['dual_margin']['actual_continue_margins']+fs['dual_margin']['actual_STOP_margins'])>=g['chosen_floor']-1e-5
wrest={z['mode'] for z in n if z['stage']=='W_restore' and z['exact']};assert 'dual_margin'in wrest
post=[z for z in n if z['stage']=='teacher_stop_after' and z['mode'] in wrest];assert len(post)==8*len(wrest) and all(z['exact_owner']and len(z['rows'])==1 and z['rows'][0]['dot_error']<1e-5 for z in post) and sum(z['stage']=='teacher_context_restore_after' and z['mode']in wrest and z['exact'] for z in n)==2*len(wrest)
keys={z['case']:z for z in base+extra};assert len(keys)==32
qualified=[z for z in rr if (z['label'],z['ctx']) in restored];excluded=[z for z in rr if (z['label'],z['ctx']) not in restored];assert all(z['row']['full_rank'][0]['full_vocabulary_count']==50257 for z in qualified)
for lab,ctx in restored:
 rows=[z for z in qualified if z['label']==lab and z['ctx']==ctx];expected=[z for z in base+extra if z['ctx']==ctx and (lab.startswith('fit_')or z['label']==lab)];assert len(rows)==len(expected) and {z['case']for z in rows}=={z['case']for z in expected}
 if lab.startswith('fit_'): assert all(z['first_read']['read_sha']==keys[z['case']]['first_read']['read_sha'] for z in rows)
def stats(q):
 return {'n':len(q),'available':sum(z['row']['full_rank'][0]['eventful']for z in q),'exact':sum(z['row']['exact_eos']for z in q),'train_exact':sum(z['row']['exact_eos']and z['row']['split']=='train'for z in q),'heldout':sum(z['row']['exact_eos']and z['row']['split']=='heldout'for z in q),'immediate_EOS':sum(z['row']['immediate_eos']for z in q),'heldout_immediate_EOS':sum(z['row']['immediate_eos']and z['row']['split']=='heldout'for z in q)}
panels={}
for lab in ('after_training','extra_before','fit_dual_margin','fit_norm_sham'):
 q=[z for z in qualified if z['label']==lab];panels[lab]={'original':stats([z for z in q if z['case'] in {v['case']for v in base}]),'extra':stats([z for z in q if z['case'] in {v['case']for v in extra}]),'by_context':{str(ctx):stats([z for z in q if z['ctx']==ctx])for ctx in (0,1)}}
print(json.dumps({tag:{'scope':'only complete per-context restored panels; no final sham W rollback unless explicitly recorded','free':len(qualified),'eval_ticks':sum(z['row']['physical_ticks']for z in qualified)+sum(z['physical_ticks']for z in stop+post),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'history':h,'fit_gate':g,'fit':list(fs.values()),'teacher_stop_after':[{'mode':z['mode'],'case':z['case'],'winner':z['rows'][0]['winner']}for z in post],'W_restored_after_modes':sorted(wrest),'restored_panels':sorted(restored),'excluded_incomplete_free':[{'label':z['label'],'case':z['case'],'ctx':z['ctx']}for z in excluded],'excluded_incomplete_teacher':[z['case']for z in n if z['stage']=='teacher_stop_after' and z['mode']not in wrest],'panels':panels,'guard':guard}},indent=2))
