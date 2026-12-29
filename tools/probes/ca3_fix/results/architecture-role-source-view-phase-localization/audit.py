"""Detached diagnostic, no optimization on heldout or physical evaluation."""
import json,gzip,sys,numpy as np,statistics as st
from pathlib import Path

def load(p):
 return list(map(json.loads,gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)))
a,b=map(load,sys.argv[1:3])
def free(n,l):return {z['case']:z for z in n if z['stage']=='free' and z['label']==l}
b0,bextra,bfit=free(b,'after_training'),free(b,'extra_before'),free(b,'fit_dual_margin');a0,afit=free(a,'after_training'),free(a,'fit_dual_margin')
assert len(b0)==24 and len(bextra)==8 and len(bfit)==32 and len(afit)==24 and set(b0)==set(afit)
assert all(z['row']==a0[k]['row'] and z['first_read']['read_sha']==a0[k]['first_read']['read_sha'] for k,z in b0.items())
assert sum(z['stage']=='W_restore' and z['mode']=='dual_margin' and z['exact'] for z in b)==1
train={k:z for k,z in b0.items() if z['row']['split']=='train'};assert len(train)==8 and all(z['row']['split']=='train' for z in bextra.values())
stops={z['case']:z['rows'][0] for z in b if z['stage']=='teacher_stop'};assert set(stops)==set(train)|set(bextra)
assert all(z['eventful'] for z in stops.values())
assert all(z['first_read']['read_sha']==bfit[k]['first_read']['read_sha'] for k,z in (b0|bextra).items())
assert all(z['first_read']['read_sha']==a0[k]['first_read']['read_sha'] for k,z in afit.items())
def norm(x):
 x=np.asarray(x);return x/max(np.linalg.norm(x),1e-12)
T=np.stack([norm(z['first_read']['read']) for z in train.values()]);T2=np.stack([norm(z['first_read']['read']) for z in bextra.values()]);S=np.stack([norm(stops[k]['feature']) for k in train]);S2=np.stack([norm(stops[k]['feature']) for k in bextra]);
def margin(z,y):
 r=z['first_read'];i=r['actor_ids'].index(y);return r['actor_scores'][i]-r['eos']
rows=[]
for k,z in b0.items():
 if z['row']['split']!='heldout':continue
 u=norm(z['first_read']['read']);y=z['row']['target'];t=float((T@u).max());s=float((S@u).max());t2=max(t,float((T2@u).max()));s2=max(s,float((S2@u).max()));
 rows.append({'case':k,'first_sha_exact':True,'nearest_first_original':t,'nearest_STOP_original':s,'nearest_first_augmented':t2,'nearest_STOP_augmented':s2,'stock_target_minus_EOS':margin(z,y),'original_fit_target_minus_EOS':margin(afit[k],y),'augmented_fit_target_minus_EOS':margin(bfit[k],y),'stock_EOS':z['row']['immediate_eos'],'original_fit_EOS':afit[k]['row']['immediate_eos'],'augmented_fit_EOS':bfit[k]['row']['immediate_eos'],'stock_exact':z['row']['exact_eos'],'original_fit_exact':afit[k]['row']['exact_eos'],'augmented_fit_exact':bfit[k]['row']['exact_eos']})
assert len(rows)==16
out={'n':len(rows),'nearest_STOP_gt_first_original':sum(r['nearest_STOP_original']>r['nearest_first_original'] for r in rows),'nearest_STOP_gt_first_augmented':sum(r['nearest_STOP_augmented']>r['nearest_first_augmented'] for r in rows),'median_nearest_first_original':st.median(r['nearest_first_original'] for r in rows),'median_nearest_first_augmented':st.median(r['nearest_first_augmented'] for r in rows),'median_nearest_STOP_original':st.median(r['nearest_STOP_original'] for r in rows),'median_nearest_STOP_augmented':st.median(r['nearest_STOP_augmented'] for r in rows)}
for arm in ('stock','original_fit','augmented_fit'):
 out[arm]={'median_target_minus_EOS':st.median(r[arm+'_target_minus_EOS'] for r in rows),'immediate_EOS':sum(r[arm+'_EOS'] for r in rows),'exact':sum(r[arm+'_exact'] for r in rows)}
print(json.dumps({'scope':'detached comparison of actual, unchanged first-read features and actual native observed scores. No new eval or learning; heldout never used in fitting.','stats':out,'rows':rows},indent=2))
