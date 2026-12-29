"""Post-hoc native readout decomposition; same actual W, same expected-prefix positions only."""
import argparse,json,hashlib,statistics,collections
from pathlib import Path
import torch
from probe import sha,PIN
def load(root,seed,arm):
 return json.loads((root/f'drift_{seed}_{arm}.json').read_text())['result']
def panel(a):
 return next(p for p in a['panels'] if p['donor']=='factor')
def margin_basis(W,ids,eos):
 ids=[i for i in ids if i!=eos];D=(W[:,ids]-W[:,eos: eos+1]).double().T
 _,s,v=torch.linalg.svd(D,full_matrices=False)
 r=s>max(float(s[0])*1e-8,1e-10);return v[r],s[r]
def project(x,B):
 return B.T@(B@x)
def one(root,seed,other):
 a,b=load(root,seed,'factor'),load(root,seed,other);p,q=panel(a),panel(b)
 z=json.loads((root/f'donor_{seed}_factor.json').read_text())
 assert z['source']==PIN and p['donor_sha']==q['donor_sha']==z['W'];assert a['post_state']['owners_sha']==b['post_state']['owners_sha']==z['owners_sha']
 W=torch.load(root/f'donor_{seed}_factor.pt',map_location='cpu',weights_only=True);assert sha(W)==z['W'] and list(W.shape)==z['shape'] and torch.isfinite(W).all()
 eos=50256;ids=sorted(set(t for c in a['base']['cases'] for t in c['alternative'])|{eos});B,sv=margin_basis(W,ids,eos);rows=[];key=lambda r:(r['i'],r['source_mode']);ys={key(r):r for r in q['queries'] if r['kind']=='known'}
 for x in p['queries']:
  if x['kind']!='known':continue
  y=ys[key(x)];assert x['source']==y['source'] and x['expected']==y['expected'] and x['lease_owner']==y['lease_owner']==x['expected_owner']
  yd={(r['pos'],tuple(r['prefix'])):r for r in y['distributions']}
  for r in x['distributions']:
   k=(r['pos'],tuple(r['prefix']))
   if k not in yd or list(k[1])!=x['expected'][:k[0]]:continue
   s=yd[k];target=r['target'];assert target==s['target']==x['expected'][k[0]] and target in ids
   u=torch.tensor(r['read'],dtype=torch.float32);v=torch.tensor(s['read'],dtype=torch.float32)
   # Validate selected stored native logits and full native vocabulary argmax.
   lu=u@W;lv=v@W
   assert torch.allclose(lu[r['ids']],torch.tensor(r['logits']),atol=2e-5,rtol=1e-6)
   assert torch.allclose(lv[s['ids']],torch.tensor(s['logits']),atol=2e-5,rtol=1e-6)
   assert int(lu.argmax())==r['decision_argmax'] and int(lv.argmax())==s['decision_argmax']
   competitor=next(int(i) for i in lu.argsort(descending=True)[:2] if int(i)!=target)
   delta=v.double()-u.double();vis=project(delta,B);ortho=delta-vis
   # Observed strongest failed-host competitor can be outside the old contrast set.
   w=(W[:,target]-W[:,competitor]).double();dm=float(delta@w);dvm=float(vis@w);dom=float(ortho@w)
   assert abs(dm-dvm-dom)<1e-8
   assert abs(dm-float((lv[target]-lv[competitor])-(lu[target]-lu[competitor])))<2e-5
   pair_contrast=[] 
   for j in ids:
    if j!=target:
     wj=(W[:,target]-W[:,j]).double();pair_contrast.append(abs(float(ortho@wj)))
   assert max(pair_contrast)<1e-7
   blocks=[float(delta[i:j]@w[i:j]) for i,j in [(0,128),(128,256),(256,384),(384,512),(512,516)]]
   assert abs(sum(blocks)-dm)<1e-8
   rows.append(dict(i=x['i'],mode=x['source_mode'],pos=k[0],prefix=list(k[1]),target=target,competitor=competitor,old_competitor=competitor in ids,owner=x['lease_owner'],source=x['source'],failed_argmax=r['decision_argmax'],other_argmax=s['decision_argmax'],failure_complete=x['byte_complete'],other_complete=y['byte_complete'],failed_margin=float(lu[target]-lu[competitor]),other_margin=float(lv[target]-lv[competitor]),margin_delta=dm,visible_margin_delta=dvm,orthogonal_margin_delta=dom,contrast_orthogonal_max=max(pair_contrast),delta_norm=float(delta.norm()),visible_norm=float(vis.norm()),orthogonal_norm=float(ortho.norm()),visible_fraction=float(vis.norm())/max(1e-12,float(delta.norm())),block_margin_delta=blocks,cosine=float(torch.nn.functional.cosine_similarity(u,v,dim=0)),failed_logit_sha=r['full_logit_sha'],other_logit_sha=s['full_logit_sha']))
 return dict(seed=seed,other=other,W_sha=z['W'],old_ids=ids,contrast_rank=len(B),singular_values=sv.tolist(),rows=rows)
def summary(a):
 rows=a['rows'];corrected=[r for r in rows if r['failed_argmax']!=r['target'] and r['other_argmax']==r['target']];worse=[r for r in rows if r['failed_argmax']==r['target'] and r['other_argmax']!=r['target']]
 return dict(seed=a['seed'],other=a['other'],old_ids=a['old_ids'],contrast_rank=a['contrast_rank'],matched_prefix_rows=len(rows),corrected=len(corrected),corrected_by_position=dict(collections.Counter(r['pos'] for r in corrected)),regressed=len(worse),median_visible_fraction=statistics.median(r['visible_fraction'] for r in rows),median_corrected_visible_fraction=statistics.median(r['visible_fraction'] for r in corrected) if corrected else None,median_corrected_cosine=statistics.median(r['cosine'] for r in corrected) if corrected else None,old_competitors=sum(r['old_competitor'] for r in rows),corrected_old_competitors=sum(r['old_competitor'] for r in corrected),median_corrected_margin_gain=statistics.median(r['margin_delta'] for r in corrected) if corrected else None,max_orthogonal_old_contrast=max(r['contrast_orthogonal_max'] for r in rows),physical_ticks_new=0)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--prior',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);ret=[one(a.prior,s,h) for s,h in [(194,'mesh_encoder_freeze'),(194,'both_freeze'),(193,'both_freeze')]]
 (a.dir/'audit.json').write_text(json.dumps(ret,ensure_ascii=False,indent=2)+'\n');(a.dir/'summary.json').write_text(json.dumps([summary(r) for r in ret],ensure_ascii=False,indent=2)+'\n');print(json.dumps([summary(r) for r in ret],indent=2))
