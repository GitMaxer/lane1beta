"""Non-deploying actual full-score onset failure and dynamic read geometry audit."""
import argparse,base64,gzip,hashlib,json,statistics
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from protection_geometry import rows as actual_reads
from diagnose import unpack,req
EOS=50256
def parse(p):
 with (gzip.open(p,'rt')if p.suffix=='.gz'else p.open())as f:return [json.loads(l)for l in f]
def one(p):
 raw=parse(p);s=raw[0];req(raw[-1]['status']=='COMPLETE','qualified source')
 a=[x for x in raw if x['stage']=='panel'and x['tag']=='post-A'];tr=[z for z in a if z['split']=='train'];req(len(tr)==16 and all(z['exact']for z in tr),'actual qualified train reads')
 X=np.stack([x for z in tr for _,x in actual_reads(z)]);_,sv,V=np.linalg.svd(X,full_matrices=False);Q=V[:int((sv>sv[0]*1e-6).sum())].T
 a0={z['key']:unpack(next(x for x in z['events']if x['stage']=='decoder_component'and x['pos']==0)['read']).astype(np.float64)for z in a}
 d=defaultdict(list)
 for z in raw:
  if z['stage']!='panel'or z['tag']not in ('final-A','final-B'):continue
  rr=z['ranks'][0];target=z['expected'][0];key=z['key'];arm=z['credit_arm'];x=unpack(next(e for e in z['events']if e['stage']=='decoder_component'and e['pos']==0)['read']).astype(np.float64)
  if not rr['eventful']:
   d[arm,z['tag'],z['split']].append(dict(key=key,status='eventless'));continue
  b=base64.b64decode(rr['score_f32_b64'],validate=True);req(hashlib.sha256(b).hexdigest()==rr['score_f32_sha256'],'native full score SHA');scores=np.frombuffer(b,dtype='<f4').astype(np.float64);req(scores.shape==(50257,)and int(scores.argmax())==rr['winner'],'actual native argmax')
  content=scores.copy();content[EOS]=-np.inf;winner=int(content.argmax());ranks=int((content>scores[target]).sum())+1
  other=content.copy();other[target]=-np.inf;target_margin=float(scores[target]-other.max())
  p0=a0.get(key);cos=float(x@p0/(np.linalg.norm(x)*np.linalg.norm(p0)))if p0 is not None else None
  residual=float(np.square(x-Q@(Q.T@x)).sum()/np.square(x).sum())
  status='exact'if z['exact']else 'EOS_only'if rr['winner']==EOS and winner==target else 'EOS_and_content_wrong'if rr['winner']==EOS else 'content_wrong'if rr['winner']!=target else 'other_stop_failure'
  d[arm,z['tag'],z['split']].append(dict(key=key,status=status,first_winner=rr['winner'],target=target,best_non_EOS=winner,non_EOS_rank=ranks,target_vs_other_content=target_margin,target_vs_EOS=float(scores[target]-scores[EOS]),dynamic_old_first_cos=cos,old_span_residual_energy=residual))
 out={}
 for (arm,tag,split),vals in d.items():
  cats=Counter(x['status']for x in vals);fail=[x for x in vals if x['status']not in ('exact','eventless')]
  out.setdefault(arm,{}).setdefault(tag,{})[split]=dict(count=len(vals),categories=cats,failed_target_vs_EOS_median=statistics.median(x['target_vs_EOS']for x in fail)if fail else None,failed_target_non_EOS_rank_median=statistics.median(x['non_EOS_rank']for x in fail)if fail else None,median_old_residual_success=statistics.median(v)if(v:=[x['old_span_residual_energy']for x in vals if x['status']=='exact'])else None,median_old_residual_failure=statistics.median(x['old_span_residual_energy']for x in fail)if fail else None,cases=vals)
 return dict(seed=s['seed'],comparison=out)
def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 d={str(i):one(p)for i,p in enumerate(a.paths)}
 a.out.write_text(json.dumps(d,indent=2,allow_nan=False))
 for v in d.values():
  print('seed',v['seed'])
  for arm,x in v['comparison'].items():
   print(arm,[(tag,split,y['categories'],y['failed_target_non_EOS_rank_median'],y['failed_target_vs_EOS_median'])for tag,q in x.items()for split,y in q.items()])
if __name__=='__main__':main()
