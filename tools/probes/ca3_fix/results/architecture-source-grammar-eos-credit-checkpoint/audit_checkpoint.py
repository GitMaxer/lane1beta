import gzip,json,numpy as np
from pathlib import Path
p=Path(__file__).parent;n=list(map(json.loads,gzip.open(p/'2333-typed-main.jsonl.gz','rt')));assert n[-1]['status']=='complete'
h=list(map(json.loads,gzip.open(p.parent/'architecture-source-grammar-type-bind/2333-typed-results/2333-typed-main.jsonl.gz','rt')))
f=[z for z in n if z['stage']=='free'];after=[z for z in f if z['label']=='after_training'];prior=[z for z in h if z['stage']=='free'and z['label']=='after_training'];fields=('decision_ids','full_rank','physical_ticks','exact_eos','finish_reason');assert len(after)==len(prior)==16 and all(x['case']==y['case']and all(x['row'][k]==y['row'][k] for k in fields)for x,y in zip(after,prior))
a=next(z['owner']for z in n if z['stage']=='state_restore'and z['label']=='after_training');b=h[-1]['owner'];assert all(a[k]==b[k]for k in ('W','bank','clock','ach'))
teacher=[z for z in n if z['stage']=='teacher'];assert len(teacher)==4 and {z['case']for z in teacher}=={z['key']for z in n[0]['cases']if z['split']=='train'} and all(z['exact_owner']for z in teacher)
rows=[r for z in teacher for r in z['rows']];assert len(rows)==8 and all(x['eventful']and x['max_dot_error']<1e-5 for x in rows)
assert len([z for z in n if z['stage']=='W_restore' and z['exact']])==3 and len([z for z in n if z['stage']=='state_restore'and z['exact']])==5
cont=[z for z in rows if z['position']==0];stop=[z for z in rows if z['position']==1];C=np.array([z['feature']for z in cont]);S=np.array([z['feature']for z in stop]);d=np.array([min(0,z['obs_target']-z['obs_eos']-.20)for z in cont])
_,sv,v=np.linalg.svd(S,full_matrices=False);rank=int((sv>np.finfo(float).eps*max(S.shape)*sv[0]).sum());Q=v[:rank];CP=C-(C@Q.T)@Q;delta=np.linalg.pinv(CP)@d
m={}
for lab in ('initial','after_training','eos_ordinary','eos_protected','eos_norm_sham'):
 q=[z['row']for z in f if z['label']==lab];assert len(q)==16
 m[lab]={'available':sum(bool(z['full_rank'][0]['eventful'])for z in q),'exact':sum(z['exact_eos']for z in q),'heldout':sum(z['exact_eos']and z['split']=='heldout'for z in q),'immediate_eos':sum(z['full_rank'][0]['winner_is_eos']for z in q)}
print(json.dumps({'scope':'one completed owner; second pending; not counted separately','historical_raw':16,'W_bank_clock_exact':True,'teacher_available':8,'teacher_stop_exact':sum(z['winner']==50256 for z in stop),'panels':m,'actual_fits':[z for z in n if z['stage']=='fit'],'detached_train_only_feasibility':{'shape':list(C.shape),'stop_rank':rank,'continue_rank':int(np.linalg.matrix_rank(C)),'protected_singular_values':np.linalg.svd(CP,compute_uv=False).tolist(),'desired':d.tolist(),'required_norm':float(np.linalg.norm(delta)),'stop_max_abs':float(np.abs(S@delta).max()),'continue_max_error':float(np.abs(C@delta-d).max()),'actual_original_cap':next(z['cap']for z in n if z['stage']=='fit_gate')}},indent=2))
