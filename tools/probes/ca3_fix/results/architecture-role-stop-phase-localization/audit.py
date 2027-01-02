import json,sys,numpy as np,statistics
from pathlib import Path
p=Path(sys.argv[1]);n=list(map(json.loads,p.read_text().splitlines()))
base={z['case']:z for z in n if z['stage']=='free'and z['label']=='after_training'};f={z['case']:z for z in n if z['stage']=='free'and z['label']=='fit_dual_margin'}
assert len(base)==48 and len(f)==24
train=[z['first_read']for z in base.values()if z['row']['split']=='train'];stops=[z['rows'][0]for z in n if z['stage']=='teacher_stop'];assert len(train)==len(stops)==8 and all(z['eventful']for z in train+stops)
def norm(x):x=np.asarray(x);return x/max(np.linalg.norm(x),1e-12)
T=np.stack([norm(z['read'])for z in train]);S=np.stack([norm(z['feature'])for z in stops]);rows=[]
for k,z in f.items():
 b=base[k];r=b['first_read'];q=z['first_read'];assert r['eventful']and q['eventful'] and r['read_sha']==q['read_sha'] and r['actor_ids']==q['actor_ids']
 y=b['row']['target'];idx=r['actor_ids'].index(y);u=norm(r['read']);old=float(r['actor_scores'][idx])-r['eos'];new=float(q['actor_scores'][idx])-q['eos']
 rows.append({'case':k,'split':b['row']['split'],'read_sha_exact':True,'nearest_first_cos':float((T@u).max()),'nearest_STOP_cos':float((S@u).max()),'mean_first_cos':float((T@u).mean()),'mean_STOP_cos':float((S@u).mean()),'old_target_EOS':old,'new_target_EOS':new,'EOS_delta':float(q['eos']-r['eos']),'target_delta':float(q['actor_scores'][idx]-r['actor_scores'][idx]),'old_first_EOS':b['row']['full_rank'][0]['winner_is_eos'],'new_first_EOS':z['row']['full_rank'][0]['winner_is_eos'],'old_exact':b['row']['exact_eos'],'new_exact':z['row']['exact_eos']})
out={}
for split in ('train','heldout'):
 z=[r for r in rows if r['split']==split]
 out[split]={'n':len(z),'first_EOS_before':sum(r['old_first_EOS']for r in z),'first_EOS_after':sum(r['new_first_EOS']for r in z),'nearest_STOP_gt_first':sum(r['nearest_STOP_cos']>r['nearest_first_cos']for r in z),'median_nearest_first':statistics.median(r['nearest_first_cos']for r in z),'median_nearest_STOP':statistics.median(r['nearest_STOP_cos']for r in z),'median_target_EOS_before':statistics.median(r['old_target_EOS']for r in z),'median_target_EOS_after':statistics.median(r['new_target_EOS']for r in z),'median_delta_EOS':statistics.median(r['EOS_delta']for r in z),'median_delta_target':statistics.median(r['target_delta']for r in z)}
print(json.dumps({'stats':out,'rows':rows,'scope':'detached actual first read/score comparison; heldout never used in fit'},indent=2))
