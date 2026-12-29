import gzip,json,sys
import numpy as np
from pathlib import Path
D=Path(sys.argv[1]);tag='2339-typed'
def load(name):return list(map(json.loads,gzip.open(D/name/f'{tag}-results'/f'{tag}-main.jsonl.gz','rt')))
a=load('architecture-source-grammar-eos-free-train-credit');b=load('architecture-source-grammar-augmented-free-credit')
def rows(n,label):return {z['case']:z['row']for z in n if z['stage']=='free'and z['label']==label}
base=rows(a,'after_training');fa=rows(a,'eos_free_train_fit');bb=rows(b,'after_training');fb=rows(b,'fit_base_eos');aug=rows(b,'fit_augmented_eos')
assert len(base)==len(fa)==len(bb)==len(fb)==len(aug)==16 and set(base)==set(fa)==set(bb)==set(fb)==set(aug)
f0=next(z for z in a if z['stage']=='fit'and z['mode']=='free_train_fit');f1=next(z for z in b if z['stage']=='fit'and z['mode']=='augmented_eos');fbase=next(z for z in b if z['stage']=='fit'and z['mode']=='base_eos')
ratio=f1['column_delta_norm'][-1]/f0['delta_norm'];assert abs(f0['delta_norm']-fbase['column_delta_norm'][-1])<1e-5
q=[]
for k in base:
 r=base[k]['full_rank'][0];g=fa[k]['full_rank'][0];h=aug[k]['full_rank'][0];assert r['feature_sha256']==bb[k]['full_rank'][0]['feature_sha256']==g['feature_sha256']==fb[k]['full_rank'][0]['feature_sha256']==h['feature_sha256']
 if base[k]['split']!='heldout':continue
 assert r['winner_is_eos'] and g['winner_is_eos'] and r['margin']<0 and g['margin']<0
 scaled=r['margin']+ratio*(g['margin']-r['margin'])
 # target rank2 in uncorrected read and unchanged non-EOS scores means all other content below target. For rank>2, never declare first.
 q.append({'case':k,'raw_rank':r['rank'],'old_target_eos':r['margin'],'base_target_eos':g['margin'],'scaled_target_eos':scaled,'scaled_target_first':scaled>0 and r['rank']==2,'actual_augmented_full_exact':aug[k]['exact_eos'],'actual_augmented_rank':h['rank']})
fr=[z['actual']for z in b if z['stage']=='free_train_read'];st=[r for z in b if z['stage']=='teacher'for r in z['rows']if r['position']==1];assert len(fr)==len(st)==8
X=np.asarray([z['feature']for z in fr[:4]]);S=np.asarray([z['feature']for z in st[:4]]);Snew=np.asarray([z['feature']for z in st[4:]])
_,sv,V=np.linalg.svd(S,full_matrices=False);rk=int((sv>max(S.shape)*np.finfo(float).eps*sv.max()).sum());Q=V[:rk]
Xp=X-(X@Q.T)@Q;desired=np.asarray([min(0,z['known_scores'][z['known_ids'].index(z['target'])]-z['known_scores'][-1]-.20)for z in fr[:4]])
delta=np.linalg.pinv(Xp)@desired;delta-=Q.T@(Q@delta)
assert abs(np.linalg.norm(delta)-f0['delta_norm'])<1e-5 and np.abs(X@delta-desired).max()<1e-6
out={'feature_hash_exact_all':16,'scale_ratio':ratio,'scaled_target_first_heldout':sum(z['scaled_target_first']for z in q),'actual_augmented_exact_heldout':sum(z['actual_augmented_full_exact']for z in q),'scaled_base_original_STOP_dot':(S@(delta*ratio)).tolist(),'scaled_base_new_STOP_dot':(Snew@(delta*ratio)).tolist(),'reconstructed_base_norm':float(np.linalg.norm(delta)),'rows':q,'scope':'detached first read arithmetic; no new native run, scaled original direction not common-STOP protected'}
print(json.dumps(out,indent=2))
