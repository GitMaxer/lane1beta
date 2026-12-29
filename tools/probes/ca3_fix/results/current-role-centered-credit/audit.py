"""Audit complete same-owner capacity contrast; separate source, output and STOP."""
import json,sys,gzip
from pathlib import Path
from collections import defaultdict,Counter
from statistics import median
import numpy as np
w=Path(sys.argv[1]);r=list(map(json.loads,(w/'phase-main.jsonl').open()))
assert r[-1]['status']=='complete' and 'exit 0' in (w/'phase-guard.log').read_text()
assert r[0]['runtime']=='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71' and r[0]['checkout']=='d8bce5d6c5147b59b21cd331584a1efc85435c44'
h=next(z for z in r if z['stage']=='historical_gate');assert h['raw_exact']==40 and h['STOP_exact']==20 and h['training_W_bank_clock_credit_exact']
c={x['key']:x for x in r[0]['cases']};assert len(c)==20
gate=next(z for z in r if z['stage']=='fit_gate')
assert len(gate['actual_train_first'])==len(gate['actual_train_STOP'])==8
assert all(c[z['case']]['split']=='train' and z['eventful']and z['dot_error']<1e-5 for z in gate['actual_train_first']+gate['actual_train_STOP'])
assert all(z['winner']==50256 for z in gate['actual_train_STOP'])
prior_path=Path(__file__).parent.parent/'current-role-contrast-capacity-credit'
prior=list(map(json.loads,gzip.open(prior_path/'results/phase-main.jsonl.gz','rt')))
pr0=[z for z in prior if z['stage']=='free' and z['label'] in ('initial','after_training')]
cur0=[z for z in r if z['stage']=='free' and z['label'] in ('initial','after_training')]
ps0=[z for z in prior if z['stage']=='stop' and z['mode']=='baseline'];cs0=[z for z in r if z['stage']=='stop' and z['mode']=='baseline']
assert len(pr0)==len(cur0)==40 and pr0==cur0 and len(ps0)==len(cs0)==20 and ps0==cs0
prior_summary=json.loads((prior_path/'summary.json').read_text())
prior_applied={z['case']:next(x for x in z['preps']if x['kind']=='selection')['applied'] for z in prior if z['stage']=='free' and z['label']=='capacity_true'}
prior_true_pairs=prior_summary['arms']['capacity_true']['heldout_role']['rows']
out={'stage128_baseline_comparison':{'raw_with_actual_scores_exact':40,'STOP_with_actual_scores_exact':20,'prior_noncentered':prior_summary['arms']['capacity_true'],'prior_noncentered_strict_gate':prior_summary['strict_native_gate'],'prior_both_applied_pairs':sum(all(prior_applied[k]for k in q['cases'])for q in prior_true_pairs),'prior_both_applied_exact':sum(all(prior_applied[k]for k in q['cases']) and q['both_exact']for q in prior_true_pairs)},'historical_gate':h,'fit_gate':{k:v for k,v in gate.items() if not k.startswith('actual_train')},'arms':{}}
F={(z['label'],z['case']):z for z in r if z['stage']=='free'}
S={(z['mode'],z['case']):z for z in r if z['stage']=='stop'}
train=[z for z in r if z['stage']=='train'];assert len(train)==3
out.update(free=len(F),eval_ticks=sum(z['row']['physical_ticks'] for z in F.values())+sum(z['physical_ticks'] for z in S.values()),train_ticks=sum(z['ticks'] for z in train),updates=sum(z['updates'] for z in train))
assert len([z for z in r if z['stage']=='restore' and z['exact']])==(4 if gate['qualifies'] else 2)
for phase in ('after_training','capacity_true','norm_sham') if gate['qualifies'] else ('after_training',):
 rows={};stopmode='baseline' if phase=='after_training' else phase
 for k,z in c.items():
  f=F[phase,k];s=S[stopmode,k]
  a=f['actual_first'];t=s['actual_STOP'];assert a['pos']==0 and t['pos']==1 and t['prefix']==[z['target']]
  assert s['exact_owner'] and (not a['eventful'] or a['dot_error']<1e-5) and (not t['eventful'] or t['dot_error']<1e-5)
  sel=[x for x in f['preps'] if x['kind']=='selection'];assert len(sel)==1;sel=sel[0]
  sc=dict(zip(a['known_ids'],a['known_scores']));alt=next(i for i in a['known_ids'] if i not in (z['target'],50256));rr=f['row']
  rows[k]={'target':z['target'],'qualified':sel['qualified'],'applied':sel['applied'],'pole_count':len(sel['actual_native_poles']),'exact':rr['exact_eos'],'first_correct':rr['first_correct'],'available':a['eventful'],'winner':a['winner'],'immediate_eos':rr['immediate_eos'],'teacher_STOP':t['eventful'] and t['winner']==50256,'first_feature_sha':a['feature_sha'],'STOP_feature_sha':t['feature_sha'],'target_minus_alternate':sc[z['target']]-sc[alt] if a['eventful'] else None,'target_minus_EOS':sc[z['target']]-sc[50256] if a['eventful'] else None,'content_margin_full':rr['full_rank'][0]['margin'],'eos_margin_teacher':t['known_scores'][-1]-max(t['max_other_score'],*t['known_scores'][:-1]) if t['eventful'] else None,'conditional_code_diff':sc[a['known_ids'][1]]-sc[a['known_ids'][0]] if a['eventful'] else None}
 role=defaultdict(list);order=defaultdict(list);phrase=defaultdict(list)
 for k,z in c.items():
  role[z['pair']].append(k)
  if z['kind']=='joint':
   order[(z['view'],z['query'],z['assignment'])].append(k)
   phrase[(z['order'],z['query'],z['assignment'])].append(k)
 def pair_agg(group,distinct):
  q=[]
  for key,ks in group.items():
   assert len(ks)==2 and len({c[k]['target']for k in ks})==(2 if distinct else 1)
   if not all(c[k]['split']=='heldout'for k in ks):continue
   v=[rows[k]for k in ks];z={'pair':str(key),'cases':ks,'both_exact':all(x['exact'] for x in v),'both_qualified':all(x['qualified']for x in v),'both_applied':all(x['applied']for x in v),'both_eventful':all(x['available']for x in v)}
   if distinct and z['both_eventful']:
    a,b=sorted(v,key=lambda x:x['target']);d1=a['conditional_code_diff'];d2=b['conditional_code_diff']
    z.update(center=(d1+d2)/2,halfcontrast=(d2-d1)/2,centered_slack=(d2-d1)/2-abs((d1+d2)/2),correct_order=d2>d1,strict_content_rank=d1<0<d2)
   q.append(z)
  return {'n':len(q),'both_exact':sum(z['both_exact']for z in q),'both_eventful':sum(z['both_eventful']for z in q),'both_qualified':sum(z['both_qualified']for z in q),'both_applied':sum(z['both_applied']for z in q),'both_applied_exact':sum(z['both_applied']and z['both_exact']for z in q),'signed_contrast_correct':sum(z.get('correct_order',False)for z in q) if distinct else None,'strict_content_rank':sum(z.get('strict_content_rank',False)for z in q) if distinct else None,'rows':q}
 def agg(ks):
  z=[rows[k]for k in ks];return {'n':len(z),'exact':sum(x['exact']for x in z),'available':sum(x['available']for x in z),'teacher_STOP':sum(x['teacher_STOP']for x in z),'immediate_EOS':sum(x['immediate_eos']for x in z),'winners':dict(Counter(str(x['winner'])for x in z)),'median_target_minus_alternate':median(x['target_minus_alternate']for x in z if x['available']) if any(x['available']for x in z) else None,'median_target_minus_EOS':median(x['target_minus_EOS']for x in z if x['available']) if any(x['available']for x in z) else None}
 out['arms'][phase]={'train':agg([k for k,z in c.items()if z['split']=='train']),'heldout':agg([k for k,z in c.items()if z['split']=='heldout']),'heldout_role':pair_agg(role,True),'heldout_order':pair_agg(order,False),'heldout_phrase':pair_agg(phrase,False),'rows':rows}
if gate['qualifies']:
 fits={z['mode']:z for z in r if z['stage']=='installed_fit'};assert set(fits)=={'capacity_true','norm_sham'}
 assert all(z['EOS_frozen'] and z['actor_common_delta_norm']<1e-5 for z in fits.values()) and np.allclose(fits['capacity_true']['norms'],fits['norm_sham']['norms'],rtol=1e-5,atol=1e-6)
 assert max(abs(x) for x in fits['capacity_true']['train_pair_centers'].values())<1e-5
 assert len([z for z in r if z['stage']=='W_restore' and z['exact']])==2
 out['installed_fits']=fits
 base=out['arms']['after_training']['rows']
 for p in ('capacity_true','norm_sham'):
  a=out['arms'][p];d=a['rows']
  a['exact_first_feature_vs_baseline']=sum(d[k]['first_feature_sha']==base[k]['first_feature_sha']for k in c)
  a['exact_STOP_feature_vs_baseline']=sum(d[k]['STOP_feature_sha']==base[k]['STOP_feature_sha']for k in c)
  a['lost_old_exact']=[k for k in c if base[k]['exact'] and not d[k]['exact']]
  a['gained_exact']=[k for k in c if not base[k]['exact'] and d[k]['exact']]
  a['lost_availability']=[k for k in c if base[k]['available'] and not d[k]['available']]
  a['lost_teacher_STOP']=[k for k in c if base[k]['teacher_STOP'] and not d[k]['teacher_STOP']]
 a=out['arms']['capacity_true'];b=out['arms']['norm_sham'];prior_a=prior_summary['arms']['capacity_true'];out['centered_vs_historical_noncentered']={'heldout_exact_delta':a['heldout']['exact']-prior_a['heldout']['exact'],'heldout_role_delta':a['heldout_role']['both_exact']-prior_a['heldout_role']['both_exact'],'prior_lost_old':prior_a['lost_old_exact'],'new_lost_old':a['lost_old_exact'],'relative_preserved_old':sorted(set(prior_a['lost_old_exact'])-set(a['lost_old_exact']))};prior_true={z['case']:z for z in prior if z['stage']=='free' and z['label']=='capacity_true'}
 old_stop={z['case']:z for z in prior if z['stage']=='stop' and z['mode']=='capacity_true'}
 comparison=out['centered_vs_historical_noncentered']
 comparison['same_free_decision_ids']=sum(F['capacity_true',k]['row']['decision_ids']==prior_true[k]['row']['decision_ids']for k in c)
 comparison['same_actual_first_feature']=sum(F['capacity_true',k]['actual_first']['feature_sha']==prior_true[k]['actual_first']['feature_sha']for k in c)
 comparison['same_actual_STOP_feature']=sum(S['capacity_true',k]['actual_STOP']['feature_sha']==old_stop[k]['actual_STOP']['feature_sha']for k in c)
 before={q['pair']:q for q in prior_a['heldout_role']['rows']}
 comparison['pair_center_contrast_changes']=[{'pair':q['pair'],'old_center':before[q['pair']]['center'],'new_center':q['center'],'old_halfcontrast':before[q['pair']]['halfcontrast'],'new_halfcontrast':q['halfcontrast'],'old_centered_slack':before[q['pair']]['halfcontrast']-abs(before[q['pair']]['center']),'new_centered_slack':q['centered_slack'],'both_applied':q['both_applied']}for q in a['heldout_role']['rows']]
 out['strict_native_gate']=a['heldout_role']['both_exact']>max(out['arms']['after_training']['heldout_role']['both_exact'],b['heldout_role']['both_exact']) and not any(a[k]for k in ('lost_old_exact','lost_availability','lost_teacher_STOP'))
print(json.dumps(out,indent=2,allow_nan=False))
