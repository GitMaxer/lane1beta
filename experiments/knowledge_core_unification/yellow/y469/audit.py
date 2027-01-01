"""Compact exact native physical intervention receipt audit; no new native ticks."""
import argparse,json,hashlib
from pathlib import Path
SEEDS=(27591,27593,27597)

def check(r):
 p=r['report'];assert r['rollback_exact'] and p['registered_vocab_count']==50257 and p['observed_rollout_receipts_verified'] and p['physical_ticks']==sum(x['physical_ticks'] for x in p['rows']);return dict(ticks=p['physical_ticks'],owner=r['owner_sha'],rows=[dict(id=x['case_id'],phase=x['family_id'],correct=x['completed_correct'],eos=x['learned_eos'],output=x['observed_output'],event=next(z['native_eventful'] for z in r['rows'] if z['id']==x['case_id'] and z['position']==0)) for x in p['rows']])

def audit(p):
 raw=p.read_bytes();d=json.loads(raw);assert d['status']=='complete' and d['final_C_rollback_exact'];t=sum(s['ticks'] for s in d['training']);a={}
 for name,r in d['arms'].items():
  ar={k:check(r[k]) for k in ('fit','held')};t+=sum(v['ticks'] for v in ar.values())
  if 'swap' in r:
   s=r['swap'];assert s['all_nonselected_bytes_exact'] and s['receiver_before']==d['C_state'] and s['hybrid_sha']==ar['fit']['owner']==ar['held']['owner'];assert s['receiver_clock']==[60,60];assert s['source_clock']==([60,60] if name=='same' else [40,40]);ar['swap']=s
  a[name]=ar
 for k in ('B_fit_prior','B_fit_admission'):t+=check(d[k])['ticks']
 for mode in ('fit','held'):
  x=d['arms']['B_prior'][mode];y=d['arms']['B_full_restore'][mode];assert x['owner_sha']==y['owner_sha']==d['B_state'];assert [(z['x']['sha'],z['scores_sha'],z['selected']) for z in x['rows']]==[(z['x']['sha'],z['scores_sha'],z['selected']) for z in y['rows']]
  x=d['arms']['C_prior'][mode];y=d['arms']['same'][mode];assert x['owner_sha']==y['owner_sha']==d['C_state'];assert [(z['x']['sha'],z['scores_sha'],z['selected']) for z in x['rows']]==[(z['x']['sha'],z['scores_sha'],z['selected']) for z in y['rows']]
 return dict(seed=d['seed'],raw_sha=hashlib.sha256(raw).hexdigest(),ticks=t,training=d['training'],prior_projector_sha=d['prior_projector_sha'],B_full_restore_bitwise=True,C_same_bitwise=True,final_C_rollback_exact=True,arms=a)

def main():
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('out',type=Path);a=p.parse_args();d=[audit(a.directory/f'{s}.json') for s in SEEDS];a.out.write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n');print(sum(x['ticks'] for x in d))
if __name__=='__main__':main()
