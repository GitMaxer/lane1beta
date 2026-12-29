"""Actual observed train-only full score counterfactual local error direction, no update."""
import argparse,base64,hashlib,json,statistics
from pathlib import Path
import numpy as np
import torch
from phase_error import contrast,EOS
def main():
 p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 d=[]
 with a.path.open()as f:
  for l in f:
   z=json.loads(l)
   if z['stage']!='panel' or z.get('credit_arm')!='slack_compensated' or z['tag']not in ('final-A','final-B')or z['split']!='train':continue
   rr=z['ranks'][0];assert rr['eventful'];b=base64.b64decode(rr['score_f32_b64'],validate=True);assert hashlib.sha256(b).hexdigest()==rr['score_f32_sha256']
   scores=torch.from_numpy(np.frombuffer(b,dtype='<f4').copy());assert scores.numel()==50257
   target=z['expected'][0];prob=scores.softmax(0);e=-prob.clone();e[target]+=1;_,r=contrast(e,target,EOS,'ONSET')
   d.append(dict(key=z['key'],phase=z['tag'],native_exact=z['exact'],native_first_winner=rr['winner'],target=target,P_EOS=float(prob[EOS]),P_target=float(prob[target]),target_margin_EOS=float(scores[target]-scores[EOS]),**r))
 assert len(d)==32
 q=[x for x in d if not x['native_exact']]
 result=dict(actual_full_score_train_only=len(d),failed_train_only=len(q),median_contrast_gain_all=statistics.median(x['contrast_ratio']for x in d),median_contrast_gain_failed=statistics.median(x['contrast_ratio']for x in q),median_native_EOS_probability_failed=statistics.median(x['P_EOS']for x in q),heldout_fit=False,actual_native_updates=0,rows=d)
 a.out.write_text(json.dumps(result,indent=2,allow_nan=False));print({k:v for k,v in result.items()if k!='rows'})
if __name__=='__main__':main()
