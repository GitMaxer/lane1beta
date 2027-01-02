import json,gzip,sys,numpy as np,statistics as st
from pathlib import Path
w=Path(sys.argv[1]);tag='2391-neutral';n=list(map(json.loads,(w/f'{tag}-main.jsonl').open()));guard=(w/f'{tag}-guard.log').read_text();assert 'exit 0'in guard and n[-1]['status']=='complete'
h=list(map(json.loads,gzip.open(Path(__file__).parent.parent/'architecture-relational-code-recovery-matched-margin'/f'{tag}-results'/f'{tag}-main.jsonl.gz','rt')))
assert n[0]['runtime']==h[0]['runtime'] and n[0]['torch']==h[0]['torch'] and n[0]['cases']==h[0]['cases']
for phase in ('initial','after_training'):
 q=[z for z in n if z['stage']=='free' and z['label']==phase];p=[z for z in h if z['stage']=='free' and z['label']==phase];assert len(q)==len(p)==16 and all(z['case']==v['case']and z['row']==v['row']for z,v in zip(q,p))
for k in ('W','bank','clock'):assert n[-1]['owner'][k]==h[-1]['owner'][k]
tr=[z for z in n if z['stage']=='train'];ht=[z for z in h if z['stage']=='train'];assert len(tr)==len(ht)==3 and all(all(x[k]==y[k]for k in ('schedule','ticks','credits'))and all(x['after'][k]==y['after'][k] for k in ('W','bank','clock'))for x,y in zip(tr,ht))
assert len([z for z in n if z['stage']=='state_restore' and z['exact']])==2
case={z['key']:z for z in n[0]['cases']};F={z['case']:z for z in n if z['stage']=='phase_first_read'};T={z['case']:z for z in n if z['stage']=='phase_teacher_stop'};assert len(F)==len(T)==16 and set(F)==set(T)==set(case) and all(z['exact_owner']and len(z['rows'])==1 for z in T.values())
S={k:z['rows'][0]for k,z in T.items()};b={z['case']:z['row']for z in h if z['stage']=='free'and z['label']=='after_training'};f={z['case']:z['row']for z in h if z['stage']=='free'and z['label']=='fit_capacity_margin'};assert len(b)==len(f)==16
train=[k for k,z in case.items()if z['split']=='train'];assert len(train)==4
assert all(F[k]['feature_sha']==b[k]['full_rank'][0]['feature_sha256']==f[k]['full_rank'][0]['feature_sha256'] for k in F)
assert all(z['dot_error']<1e-5 for z in list(F.values())+list(S.values()) if z['eventful'])
assert all(F[k]['eventful']and S[k]['eventful']for k in train)
def norm(z):
 x=np.asarray(z['feature']);return x/max(np.linalg.norm(x),1e-12)
def near(z,ref):return max(float(norm(z)@norm(v))for v in ref)
rows=[]
for k,z in case.items():
 if z['split']!='heldout':continue
 trf=[F[x]for x in train];trs=[S[x]for x in train];same=[F[x]for x in train if case[x]['target']==z['target']];other=[F[x]for x in train if case[x]['target']!=z['target']]
 q=F[k];a=S[k];row={'case':k,'source_tokens':len(z['ids']),'family':z['family'],'role':z['role'],'target':z['target'],'first_available':q['eventful'],'teacher_stop_available':a['eventful'],'teacher_stop_winner':a['winner'],'same_first_feature_sha':True,'native_first_ticks':b[k]['full_rank'][0]['tick_after']-b[k]['full_rank'][0]['tick_before'],'teacher_total_ticks':T[k]['physical_ticks'],'baseline_first_margin':b[k]['full_rank'][0]['margin'],'prior_true_fit_first_margin':f[k]['full_rank'][0]['margin'],'prior_true_fit_first_EOS':f[k]['immediate_eos'],'baseline_immediate_EOS':b[k]['immediate_eos'],'baseline_exact':b[k]['exact_eos'],'prior_true_fit_exact':f[k]['exact_eos']}
 if q['eventful']:
  old_target=q['known_scores'][q['known_ids'].index(z['target'])];old_EOS=q['known_scores'][-1];assert q['known_ids'][-1]==50256 and f[k]['full_rank'][0]['winner']==50256
  new_target=f[k]['full_rank'][0]['target_score'];new_EOS=new_target-f[k]['full_rank'][0]['margin'];row.update(baseline_target_minus_EOS=old_target-old_EOS,actual_target_shift=new_target-old_target,actual_EOS_shift=new_EOS-old_EOS,fit_target_minus_EOS=new_target-new_EOS)
  row.update(nearest_TRAIN_first=near(q,trf),nearest_TRAIN_STOP=near(q,trs),nearest_TRAIN_first_same_target=near(q,same),nearest_TRAIN_first_other_target=near(q,other));row['own_teacher_STOP_cos']=float(norm(q)@norm(a))if a['eventful']else None
 rows.append(row)
summary={}
for name,rs in [('all',rows),*[(f'length_{L}',[r for r in rows if r['source_tokens']==L])for L in sorted({r['source_tokens']for r in rows})]]:
 av=[r for r in rs if r['first_available']];summary[name]={'n':len(rs),'available':len(av),'teacher_stop_available':sum(r['teacher_stop_available']for r in rs),'nearest_STOP_gt_first':sum(r['nearest_TRAIN_STOP']>r['nearest_TRAIN_first']for r in av),'nearest_other_target_gt_same':sum(r['nearest_TRAIN_first_other_target']>r['nearest_TRAIN_first_same_target']for r in av),'median_nearest_first':st.median(r['nearest_TRAIN_first']for r in av)if av else None,'median_nearest_STOP':st.median(r['nearest_TRAIN_STOP']for r in av)if av else None,'median_baseline_target_minus_EOS':st.median(r['baseline_target_minus_EOS']for r in av)if av else None,'median_target_shift':st.median(r['actual_target_shift']for r in av)if av else None,'median_EOS_shift':st.median(r['actual_EOS_shift']for r in av)if av else None,'median_fit_target_minus_EOS':st.median(r['fit_target_minus_EOS']for r in av)if av else None,'baseline_exact':sum(r['baseline_exact']for r in rs),'prior_true_fit_exact':sum(r['prior_true_fit_exact']for r in rs),'prior_true_fit_EOS':sum(r['prior_true_fit_first_EOS']for r in rs)}
rr=[z for z in n if z['stage']=='free'];out={tag:{'scope':'actual physical contrast, heldout teacher prefixes only evaluated, no fit','free':len(rr),'eval_ticks':sum(z['row']['physical_ticks']for z in rr)+sum(z['physical_ticks']for z in T.values()),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'stage113_original_raw_exact':32,'state_restore':True,'summary':summary,'rows':rows,'guard':guard}}
print(json.dumps(out,indent=2))
