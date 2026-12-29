"""Recompute published Wave26 metrics from newly recreated actual factor-donor panels."""
import argparse,hashlib,json,math
from pathlib import Path
import torch
from functional_drift import one,summary
def eq(a,b,path=''):
 if type(a) is float or type(b) is float:
  assert isinstance(a,(int,float)) and isinstance(b,(int,float)) and math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-6),(path,a,b)
 elif isinstance(a,dict):
  assert set(a)==set(b),(path,set(a),set(b))
  for k in a:eq(a[k],b[k],path+'/'+k)
 elif isinstance(a,list):
  assert len(a)==len(b),(path,len(a),len(b))
  for i,(x,y) in enumerate(zip(a,b)):eq(x,y,path+'/'+str(i))
 else:assert a==b,(path,a,b)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 out=[one(a.dir,s,h) for s,h in [(194,'mesh_encoder_freeze'),(194,'both_freeze'),(193,'both_freeze')]]
 published=json.loads((a.prior/'summary.json').read_text());obs=json.loads(json.dumps([summary(z) for z in out]));eq(obs,published)
 ex=json.loads((a.prior/'evidence_excerpt.json').read_text());n=0
 for old,new in zip(ex,out):
  for key in ('seed','other','W_sha','old_ids','contrast_rank'):eq(old[key],new[key],key)
  key=lambda r:(r['i'],r['mode'],r['pos'],tuple(r['prefix']))
  rows={key(r):r for r in new['rows']}
  for r in old['rows']:
   q=rows[key(r)];assert q['failed_logit_sha']==r['failed_logit_sha'] and q['other_logit_sha']==r['other_logit_sha'];eq(q,r,'excerpt');n+=1
 hosts=[]
 for seed,arm in [(193,'factor'),(194,'factor'),(193,'both_freeze'),(194,'both_freeze'),(194,'mesh_encoder_freeze')]:
  f=a.dir/f'drift_{seed}_{arm}.json';d=json.loads(f.read_text())['result'];assert d['exact_public_pre_post']
  hosts.append(dict(seed=seed,arm=arm,physical_ticks=d['physical_ticks'],SLL=d['sll'],pre=d['pre_state'],post=d['post_state'],local_raw_sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
 manifest={line.split()[1]:line.split()[0] for line in (a.prior.parent/'wave-22-plasticity-localization'/'LOCAL_DONOR_SHA256SUMS').read_text().splitlines()};donors={}
 for seed in (193,194):
  f=a.dir/f'donor_{seed}_factor.pt';got=hashlib.sha256(f.read_bytes()).hexdigest();assert got==manifest[f.name];donors[f.name]=got
 raw=(json.dumps(out,ensure_ascii=False,indent=2)+'\n').encode();original_sha=(a.prior/'LOCAL_RECEIPTS_SHA256SUMS').read_text().split()[0];actual_sha=hashlib.sha256(raw).hexdigest();assert actual_sha==original_sha
 (a.dir/'audit_identical.json').write_bytes(raw)
 result=dict(summary_exact_within_tolerance=True,public_excerpt_rows_exact_logit_hash=n,host_receipts=hosts,comparisons=obs,original_serialized_donor_sha256=donors,original_audit_sha256=actual_sha,original_audit_byte_exact=True)
 (a.dir/'rebuild_summary.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
 (a.dir/'rebuild_audit.json').write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
 print('VERIFIED',len(hosts),n,sum(z['physical_ticks'] for z in hosts),sum(z['SLL'] for z in hosts))
