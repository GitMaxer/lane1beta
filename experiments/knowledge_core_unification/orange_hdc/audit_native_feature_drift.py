import json,sys,hashlib
from pathlib import Path
import numpy as np
EOS=50256

def feature(row):
 x=np.asarray(row.get('feature',[]),dtype=np.float64)
 return x if row.get('eventful')and x.shape==(516,)and np.linalg.norm(x)>0 else None

def unit(x):return x/np.linalg.norm(x)
def cosine(x,y):return float(unit(x)@unit(y))
def phase_rows(panel,keys):return [(k,panel[k]['rows'][0])for k in keys if panel[k]['rows']]

def audit(p):
 raw=p.read_bytes();r=json.loads(raw);v=json.loads(p.with_name(p.stem+'_VERIFIED.json').read_text());assert v['source_sha']==hashlib.sha256(raw).hexdigest()and r['status']==v['status']=='complete';out={}
 for mode,a in r['arms'].items():
  pre=a['evaluations']['A6'];post=a['evaluations']['B3'];b1=a['evaluations']['B1'];cr=[]
  for l in a['lessons']:
   if l['phase']!='B':continue
   for c in l['credit']:
    if c['native_updated']:
     q=c['local'];cr.append(dict(sid=l['sid'],wave=l['wave'],target=c['target'],applied=q['applied_norm'],previous_rows=q['previous_rows'],previous_positive=q['previous_positive'],lost=q['previous_positive']-q['previous_positive_retained']))
  A_train=[feature(pre[k]['rows'][0])for k in r['A']];A_train=[x for x in A_train if x is not None];rank=0;basis=None
  if A_train:
   u,s,_=np.linalg.svd(np.stack(A_train).T,full_matrices=False);rank=int((s>1e-8).sum());basis=u[:,:rank]
  bp={}
  for k in r['B']:
   z=post[k]['rows'][0];x=feature(z);target=post[k]['expected_ids'][0]
   if x is not None:bp.setdefault(target,[]).append(unit(x))
  bp={k:unit(np.sum(v,axis=0))for k,v in bp.items()};rows=[]
  for k in r['A']+r['AH']:
   z0=pre[k]['rows'][0];z1=b1[k]['rows'][0];z2=post[k]['rows'][0];x0,x1,x2=map(feature,(z0,z1,z2));o=dict(sid=k,split='train'if k in r['A']else'held',expected=pre[k]['expected_ids'][0],winner_A6=z0['winner'],winner_B1=z1['winner'],winner_B3=z2['winner'],correct_A6=pre[k]['correct'],correct_B1=b1[k]['correct'],correct_B3=post[k]['correct'],eventful=[bool(z['eventful'])for z in (z0,z1,z2)],margins=[z.get('target_margin')for z in(z0,z1,z2)],target_minus_eos=[z.get('target_minus_eos')for z in(z0,z1,z2)])
   if x0 is not None and x2 is not None:
    o.update(cos_A6_B3=cosine(x0,x2),l2_A6_B3=float(np.linalg.norm(x0-x2)),A6_span_residual=float(np.linalg.norm(x2-basis@(basis.T@x2))/np.linalg.norm(x2))if basis is not None else None)
    if z2['winner']in bp:o['B3_actual_winner_prototype_cos']=cosine(x2,bp[z2['winner']]);o['A6_to_B3_winner_prototype_cos']=cosine(x0,bp[z2['winner']])
   if x0 is not None and x1 is not None:o['cos_A6_B1']=cosine(x0,x1)
   rows.append(o)
  out[mode]=dict(Credit_rows=cr,credit_count=len(cr),positive_losses=sum(x['lost']for x in cr),any_loss_writes=sum(x['lost']>0 for x in cr),applied_norm_sum=sum(x['applied']for x in cr),A_train_rank=rank,queries=rows)
 return dict(seed=r['seed'],source_sha=v['source_sha'],arms=out)
if __name__=='__main__':
 b=Path(__file__).parent;o=Path(sys.argv[1]);o.write_text(json.dumps(dict(status='complete',rows=[audit(b/f'HDC06_NATIVE_{s}.json')for s in(8921,8923)]),indent=2,allow_nan=False)+'\n')
