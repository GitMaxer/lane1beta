"""Actual native writer on disposable synthetic W, actual observed training read."""
import argparse,base64,gzip,json,hashlib
from pathlib import Path
import numpy as np
import torch
from credit import writer,sha,req
def read(p):
 with gzip.open(p,'rt')as f:return [json.loads(l)for l in f]
def unpack(t):
 b=base64.b64decode(t['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(t['dtype']))
 req(hashlib.sha256(b).hexdigest()==t['sha256']and np.isfinite(a).all(),'actual tensor hash');return a.copy().astype(np.float64)
def ref(z):
 out=[]
 for r,d in zip(z['ranks'],[x for x in z['events']if x['stage']=='decoder_component']):
  if r['eventful']and (r['position']==0 or r['position']==1 and r['prefix']==z['expected'][:1] and r['winner']==50256):out.append(unpack(d['read']))
 return out
def one(path):
 a=read(path);req(a[-1]['status']=='COMPLETE','qualified raw')
 A=[z for z in a if z['stage']=='panel'and z['tag']=='post-A'and z['split']=='train'];req(len(A)==16 and all(z['exact']for z in A),'old train qualified')
 X=np.stack([x for z in A for x in ref(z)]);u,sv,v=np.linalg.svd(X,full_matrices=False);rank=int((sv>sv[0]*1e-6).sum());Q=torch.from_numpy(v[:rank,:].T.copy())
 choices=sorted([z for z in a if z['stage']=='panel'and z['tag']=='final-B'and z['split']=='train'and z['ranks'][0]['eventful']],key=lambda z:z['key']);z=choices[0];rr=z['ranks'][0];x=torch.from_numpy(ref(z)[0].astype(np.float32));b=base64.b64decode(rr['score_f32_b64'],validate=True);req(hashlib.sha256(b).hexdigest()==rr['score_f32_sha256'],'recorded full logits')
 scores=torch.from_numpy(np.frombuffer(b,dtype='<f4').copy());e=-torch.softmax(scores,0);e[z['expected'][0]]+=1.
 gen=torch.Generator().manual_seed(8503);W0=torch.randn((516,50257),generator=gen,dtype=torch.float32)*.001
 out={}
 for mode in ('stock','protected','norm_sham'):
  W=W0.clone();record=writer(W,x,e,.01,Q,mode);d=W-W0
  # Avoid dense double materialization: compute projected change in tiles.
  norm=0.;prot=0.
  for j in range(0,d.size(1),2048):
   tile=d[:,j:j+2048].double();norm+=float(tile.square().sum());prot+=float((Q.T@tile).square().sum())
  record.update(delta_norm=norm**.5,protected_span_score_change_norm=prot**.5)
  out[mode]=record
  del W,d
 req(out['protected']['protected_span_score_change_norm']<1e-6 and abs(out['protected']['delta_norm']-out['norm_sham']['delta_norm'])<1e-5,'rounded protection and norm sham')
 w=W0.clone();old=sha(w)
 for opt,decay in [('rmsprop',0.),('sgd',.01)]:
  try:writer(w,x,e,.01,Q,'protected',optimizer=opt,weight_decay=decay)
  except ValueError:pass
  else:raise AssertionError('unsupported option changed native writer')
 req(sha(w)==old,'rejected option leaves weights exact')
 return dict(source=z['key'],seed=a[0]['seed'],mode=a[0]['mode'],old_span_rank=rank,synthetic_disposable_weights=True,actual_observed_input=True,simulated_teacher_error=True,arms=out)
def main():
 p=argparse.ArgumentParser();p.add_argument('--continual',type=Path,required=True);p.add_argument('--fresh',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 torch.set_num_threads(1);out={}
 for name in ('facet-off','key-off'):out[name]=one(a.continual/(name+'.jsonl.gz'))
 out['fresh-facet-off']=one(a.fresh/'off.jsonl.gz')
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
 for k,v in out.items():print(k,'protected score change',[(m,x['delta_norm'],x['protected_span_score_change_norm'])for m,x in v['arms'].items()])
if __name__=='__main__':main()
