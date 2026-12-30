"""Actual full-score onset/STOP diagnostics; no counterfactual physical decode."""
import argparse,base64,json,hashlib,collections,gzip,statistics
from pathlib import Path
import numpy as np
EOS=50256
def req(v,m):
 if not v:raise RuntimeError(m)
def read(p):
 with (gzip.open(p,'rt')if p.suffix=='.gz'else p.open()) as f:
  for line in f:
   try:yield json.loads(line)
   except json.JSONDecodeError:break
def one(p):
 d=collections.defaultdict(list)
 for r in read(p):
  if r['stage']!='panel' or r.get('tag')not in ('final-A','final-B'):continue
  q=r['ranks'][0];want=r['expected'][0];b=base64.b64decode(q['score_f32_b64'],validate=True);v=np.frombuffer(b,dtype='<f4')
  req(len(v)==50257 and np.isfinite(v).all() and hashlib.sha256(b).hexdigest()==q['score_f32_sha256'],'actual full-vocab score bytes')
  non_eos=int(np.argmax(v[:EOS]));win=int(np.argmax(v))
  if q['eventful']:req(win==q['winner'],'actual winner')
  kind='eventless'if not q['eventful']else 'exact'if r['exact']else 'premature_EOS_content_rank1'if win==EOS and non_eos==want else 'premature_EOS_wrong_content'if win==EOS else 'wrong_content'if win!=want else 'continuation_or_STOP'
  d[(r['credit_arm'],r['tag'])].append(dict(key=r['key'],split=r['split'],exact=r['exact'],eventful=q['eventful'],wanted=want,winner=win,non_eos_winner=non_eos,target_EOS_margin=float(v[want]-v[EOS]),classification=kind))
 return {'/'.join(k):dict(n=len(v),counts=collections.Counter(x['classification']for x in v),median_target_EOS_margin=statistics.median(x['target_EOS_margin']for x in v if x['eventful'])if any(x['eventful']for x in v)else None,cases=v)for k,v in d.items()}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.write_text(json.dumps({x.stem:one(x)for x in a.paths},indent=2,allow_nan=False))
