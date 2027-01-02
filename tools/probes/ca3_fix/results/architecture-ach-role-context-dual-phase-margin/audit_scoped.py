import json,sys,collections
from pathlib import Path
w=Path(sys.argv[1]);out={}
for s in tuple(map(int,sys.argv[2:])) or (2273,2281):
 tag=f'{s}-context';n=list(map(json.loads,(w/f'{tag}-main.jsonl').open()));guard=(w/f'{tag}-guard.log').read_text();assert 'exit -15'in guard or ('exit 0'in guard and n[-1]['status']=='complete')
 hist=next(z for z in n if z['stage']=='historical_gate');assert hist['raw_exact']==48 and all(hist[k]for k in ('W_exact','bank_exact','clock_exact'))
 tr=[z for z in n if z['stage']=='train'];assert len(tr)==8
 rr=[z for z in n if z['stage']=='free'];base=[z for z in rr if z['label']=='after_training'];assert len(base)==48
 train=[z for z in base if z['row']['split']=='train'];assert len(train)==8 and all('full_dot_error'in z['first_read']for z in train)
 stop=[z for z in n if z['stage']=='teacher_stop'];assert len(stop)==8 and {z['case']for z in stop}=={z['case']for z in train}and all(z['exact_owner']for z in stop) and sum(z['stage']=='teacher_context_restore'and z['exact']for z in n)==2
 gate=next(z for z in n if z['stage']=='fit_gate');modes=[z['mode']for z in n if z['stage']=='fit'];rest=[z for z in n if z['stage']=='W_restore'];assert [z['mode']for z in rest]==modes[:len(rest)] and all(z['exact']for z in rest);assert 'dual_margin'in [z['mode']for z in rest]
 if gate['qualified']:
  assert all(z['first_read']['eventful']and z['first_read']['full_dot_error']<1e-5 for z in train)and all(len(t['rows'])==1 and all(r['eventful']and r['dot_error']<1e-5 for r in t['rows'])for t in stop)
  expected=['dual_margin','norm_sham']if gate['chosen_floor']is not None else [];assert modes==expected
  if expected:
   fs={z['mode']:z for z in n if z['stage']=='fit'};assert max(abs(x-y)for x,y in zip(fs['dual_margin']['actual_norms'],fs['norm_sham']['actual_norms']))<1e-5 and min(fs['dual_margin']['actual_continue_margins']+fs['dual_margin']['actual_STOP_margins'])>=gate['chosen_floor']-1e-5
   for mode in [z['mode']for z in rest]:
    post=[z for z in n if z['stage']=='teacher_stop_after'and z['mode']==mode];assert len(post)==8 and all(z['exact_owner']and len(z['rows'])==1 and z['rows'][0]['dot_error']<1e-5 for z in post)and sum(z['stage']=='teacher_context_restore_after'and z['mode']==mode and z['exact']for z in n)==2
 assert len(rr)==48+24*len(modes) and sum(z['stage']=='state_restore'and z['exact']for z in n)==2+2*len(modes)
 panels={}
 keys={z['case']for z in base if z['row']['split']=='train' or z['row']['pair'].split('-')[1].endswith(('_p2','_p3'))};assert len(keys)==24
 for lab in ('after_training',)+tuple('fit_'+m for m in modes):
  q=[z for z in rr if z['label']==lab and z['case']in keys];assert len(q)==24 and {z['case']for z in q}==keys
  g=collections.defaultdict(list)
  for z in q:g[z['row']['pair']].append(z)
  panels[lab]={'available':sum(z['row']['full_rank'][0]['eventful']for z in q),'exact':sum(z['row']['exact_eos']for z in q),'heldout':sum(z['row']['exact_eos']and z['row']['split']=='heldout'for z in q),'both':sum(len(v)==2 and all(z['row']['exact_eos']for z in v)for v in g.values()),'heldout_both':sum(len(v)==2 and v[0]['row']['split']=='heldout'and all(z['row']['exact_eos']for z in v)for v in g.values())}
 out[tag]={'free':len(rr),'eval_ticks':sum(z['row']['physical_ticks']for z in rr)+sum(z['physical_ticks']for z in stop)+sum(z['physical_ticks']for z in n if z['stage']=='teacher_stop_after' and z['mode'] in [q['mode']for q in rest]),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'history':hist,'fit_gate':gate,'teacher_stop_after':[z for z in n if z['stage']=='teacher_stop_after'and z['mode']in [q['mode']for q in rest]],'excluded_partial_teacher':[z['case']for z in n if z['stage']=='teacher_stop_after'and z['mode']not in [q['mode']for q in rest]],'W_restored_after_modes':[z['mode']for z in rest],'scope':'fully restored per-context free panels; final sham W rollback not observed; disposable owner stopped','fit':[z for z in n if z['stage']=='fit'],'panels':panels,'guard':(w/f'{tag}-guard.log').read_text()}
print(json.dumps(out,indent=2))
