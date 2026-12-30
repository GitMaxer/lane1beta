"""Explicit local CE comparison, not donor native error SHA parity."""
import hashlib,base64,json,time,sys,resource
from pathlib import Path
import numpy as np,torch
from bounded_utility import choose
torch.set_num_threads(1)
def sha(x):return hashlib.sha256(x).hexdigest()
def decode(r):
 b=base64.b64decode(r['b64'],validate=True);assert sha(b)==r['sha256']
 return np.frombuffer(b,np.float32).reshape(r['shape']).astype(np.float64)
path=Path(sys.argv[1]); expected=json.loads(Path(sys.argv[2]).read_text())[0]
hist={};h=hashlib.sha256();last=None;ce=0;total=0
for l in path.open('rb'):
 h.update(l);d=json.loads(l)
 if d['stage']=='relation_token_result':last=d
 elif d['stage']=='margin_guard':
  sid=d['lesson_id'].split('-',2)[2];pos=int(d['role']!='ONSET')
  assert last['source']==sid and last['pos']==pos and last['eventful']
  raw=base64.b64decode(last['score_f32_b64'],validate=True);assert sha(raw)==last['score_f32_sha256']
  S=np.frombuffer(raw,np.float32).copy();e=-torch.softmax(torch.from_numpy(S),dim=0);e[d['target']]+=1.;ce+=int(sha(e.numpy().tobytes())==d['native_error_sha']);total+=1
  hist.setdefault(sid,{})[pos]=(decode(d['feature']),decode(d['projected']),S,e.numpy().astype(np.float64),d['gain'],d['target'])
 elif d['stage']=='risk_snapshot':snap=d;break
assert h.hexdigest()==expected['prefix_sha256'] and len(hist)==36 and all(set(x)=={0,1}for x in hist.values())
K=sorted(hist);X=np.stack([hist[s][0][0]for s in K]);S=np.stack([hist[s][0][2]for s in K]);y=np.array([hist[s][0][5]for s in K])
C=np.array([[(X@hist[s][p][1])*hist[s][p][4]for p in (0,1)]for s in K]).transpose(0,2,1);E=np.array([[hist[s][p][3]for p in(0,1)]for s in K]);short=sorted(c['token']for c in snap['candidate_columns']);ctx=[int(s.split('-')[1])for s in K]
a=choose(K,S,y,C,E,ctx,[0,1],6,short);b=choose(K,S,y,C,E,ctx,[0,1],6,short,screen=False)
assert all(a[k]==b[k]for k in('chosen','after','objective'))
res=dict(scope='historical heterogeneous-time scores, local CE only; no common-time W or held outcome',prefix_sha=h.hexdigest(),actual_score_SHA_checks=total,native_error_matches=ce,native_error_mismatches=total-ce,strict_donor_CE_parity=False,screened=a['screened'],direct=a['direct'],order_matches_donor=a['chosen']==expected['screen']['chosen'],margins_max_delta_donor=float(np.max(np.abs(np.array(a['after'])-expected['screen']['after']))),objective_delta_donor=abs(a['objective']-expected['screen']['objective']),selected=a['chosen'],peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
Path(sys.argv[3]).write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res))
