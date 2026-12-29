"""Detached actual TRAIN free actor pair inequality diagnostics only."""
import json,itertools,sys,pathlib,numpy as np
p=pathlib.Path(sys.argv[1]);n=list(map(json.loads,p.open()));rows=[z for z in n if z['stage']=='free'and z['label']=='after_training'];assert len(rows)==48
train=[z for z in rows if z['row']['split']=='train'];assert len(train)==8 and all(z['first_read']['eventful']and z['first_read']['dot_error']<1e-5 for z in train)
actors=sorted({t for z in train for t in z['first_read']['actor_ids']});assert len(actors)==4
d=len(train[0]['first_read']['read'])
def design(z):
 r=z['first_read'];ids=r['actor_ids'];target=z['row']['target'];assert target in ids and len(ids)==2
 ti=ids.index(target);other=ids[1-ti];A=np.zeros((len(actors),d));A[actors.index(target)]=r['read'];A[actors.index(other)]=-np.array(r['read'])
 margin=r['actor_scores'][ti]-r['actor_scores'][1-ti]
 return A.reshape(-1),margin
A=np.stack([design(z)[0]for z in train]);actual=np.array([design(z)[1]for z in train]);b=.20-actual
def solve(A,b):
 sols=[]
 for k in range(1,len(b)+1):
  for ids in itertools.combinations(range(len(b)),k):
   I=list(ids);B=A[I];q=np.linalg.pinv(B@B.T)@b[I];x=B.T@q;slack=A@x-b
   if q.min()>=-1e-8 and slack.min()>=-1e-8 and np.max(np.abs(slack[I]))<1e-8:
    sols.append((float(np.linalg.norm(x)),I,x,slack,q))
 assert sols
 return min(sols,key=lambda v:v[0])
norm,active,x,slack,lam=solve(A,b)
g={}
for z in rows:
 r=z['first_read'];k=z['row']['pair'];v=g.setdefault(k,[])
 if not r['eventful']or r['dot_error']>=1e-5:continue
 a,m=design(z);v.append({'case':z['case'],'actual_relative_margin':m,'detached_train_direction_relative_margin':m+float(a@x),'split':z['row']['split'],'actual_native_exact':z['row']['exact_eos']})
print(json.dumps({'scope':'actual fixed train free actor pair only; no STOP constraint, no full vocabulary or native generation claim','actor_ids':actors,'rank':int(np.linalg.matrix_rank(A)),'train_singular_values':np.linalg.svd(A,compute_uv=False).tolist(),'actual_train_relative_margins':actual.tolist(),'minimum_norm_no_STOP':norm,'column_norms':np.linalg.norm(x.reshape(4,d),axis=1).tolist(),'active_set':active,'slack':slack.tolist(),'dual':lam.tolist(),'pairs':g,'actual_both_train_relative':sum(len(v)==2 and v[0]['split']=='train' and all(z['actual_relative_margin']>0 for z in v)for v in g.values()),'detached_both_train_relative':sum(len(v)==2 and v[0]['split']=='train' and all(z['detached_train_direction_relative_margin']>0 for z in v)for v in g.values()),'actual_both_heldout_relative':sum(len(v)==2 and v[0]['split']=='heldout' and all(z['actual_relative_margin']>0 for z in v)for v in g.values()),'detached_both_heldout_relative':sum(len(v)==2 and v[0]['split']=='heldout' and all(z['detached_train_direction_relative_margin']>0 for z in v)for v in g.values())},indent=2))
