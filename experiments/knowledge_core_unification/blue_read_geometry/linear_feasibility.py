"""Fixed training-only detached linear residual geometry from native receipts."""
import argparse,base64,json
from pathlib import Path
import numpy as np
from diagnose import read,observation,req,sha
def evaluate(path,kind):
 raw=read(path);req(raw[-1]['status']=='COMPLETE','qualified source')
 tags=('final-A','final-B')if kind=='continual'else('post-A',)
 panels=[(observation(z),z['ranks'][0])for z in raw if z['stage']=='panel'and z['tag']in tags]
 tr=[(z,r)for z,r in panels if z['split']=='train'and z['eventful']];te=[(z,r)for z,r in panels if z['split']=='heldout']
 labels=sorted({z['target']for z,r in tr});labix={v:i for i,v in enumerate(labels)}
 def logits(r):
  b=base64.b64decode(r['score_f32_b64'],validate=True);a=np.frombuffer(b,dtype='<f4').copy();req(len(a)==50257 and sha(b)==r['score_f32_sha256'],'actual full score');return a
 X=np.stack([z['read']for z,r in tr]).astype(np.float64);Y=np.zeros((len(tr),len(labels)),np.float64)
 for j,(z,r) in enumerate(tr):
  v=logits(r);target=z['target'];orig=float(v[target]);v[target]=-np.inf
  Y[j,labix[target]]=max(0.,float(v.max())+.1-orig)
 correction,res,rank,sv=np.linalg.lstsq(X,Y,rcond=1e-6)
 err=X@correction-Y
 def score(data):
  out=[]
  for z,r in data:
   if not z['eventful']:
    out.append(dict(key=z['key'],tag=z['tag'],eventful=False,target=z['target'],actual=None,hypothetical=None));continue
   v=logits(r);w=int(v.argmax());vv=v.astype(np.float64)
   vv[labels]+=z['read'].astype(np.float64)@correction
   actual=(w==z['target']);hypothetical=(int(vv.argmax())==z['target'])
   out.append(dict(key=z['key'],tag=z['tag'],eventful=True,target=z['target'],actual=actual,hypothetical=hypothetical,old_winner=w,new_winner=int(vv.argmax()),target_delta=float(vv[z['target']]-v[z['target']])))
  return dict(count=len(out),eventful=sum(x['eventful']for x in out),actual_first_correct=sum(x['actual']is True for x in out),hypothetical_first_correct=sum(x['hypothetical']is True for x in out),cases=out)
 return dict(source=raw[0]['source'],seed=raw[0]['seed'],rank=int(rank),rows=len(tr),columns=X.shape[1],target_columns=labels,delta_frobenius=float(np.linalg.norm(correction)),desired_constraint_frobenius=float(np.linalg.norm(Y)),residual_frobenius=float(np.linalg.norm(err)),residual_max_abs=float(np.max(np.abs(err))),smallest_retained_sv=float(sv[rank-1]),largest_sv=float(sv[0]),retained_condition=float(sv[0]/sv[rank-1]),train=score(tr),held=score(te))
def main():
 p=argparse.ArgumentParser();p.add_argument('--continual',type=Path,required=True);p.add_argument('--event',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 out={}
 for name in ('same-off','same-context','facet-off','facet-context','key-off','key-context'):out[name]=evaluate(a.continual/(name+'.jsonl.gz'),'continual')
 for name in ('off','context','swapped'):out['event-'+name]=evaluate(a.event/(name+'.jsonl.gz'),'event')
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
 for k,v in out.items():print(k,'rank',v['rank'],'norm',round(v['delta_frobenius'],4),'residual',round(v['residual_frobenius'],5),'held',v['held']['actual_first_correct'],'→',v['held']['hypothetical_first_correct'],'/',v['held']['eventful'])
if __name__=='__main__':main()
