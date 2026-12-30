#!/usr/bin/env python3
"""Archived actual panel prefix fixture, explicitly not new V23 evidence."""
import argparse,copy,gzip,io,json,tempfile
from pathlib import Path
from audit_native_v23_parity import audit
from run_native_v23_parity import plan,MODES
from replay_chart_v20_detached import Parts,PARTS,sha_file
from native_hmce_core_v23 import canon,need

def main():
 p=argparse.ArgumentParser();p.add_argument('--donor',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();d=a.donor
 need(all(sha_file(d/k)==v for k,v in PARTS.items()),'exact compressed historical parts')
 _,_,train,checks=plan();found=None
 with gzip.GzipFile(fileobj=io.BufferedReader(Parts(d)))as f:
  for l in f:
   x=json.loads(l)
   if x.get('arm')=='source_cue'and x['stage']=='panel'and x['tag']=='pre'and x['key']==checks[0]:found=x;break
 need(found is not None,'actual archived panel fixture')
 z={k:found[k]for k in ('tag','expected','exact','actual','ranks','receipts','events')};z.update(stage='parity_panel',source=found['key'],mode='source_cue',implementation='old',owner_after=dict(owner=found['owner_after'],W=found['W_after'],row_sha=found['sidecar_after']))
 start=dict(stage='start',seed=4057,modes=MODES,schedule=train,checks=checks,truth_teacher_only=True)
 with tempfile.TemporaryDirectory()as tmp:
  path=Path(tmp)/'partial.jsonl'
  def check(row):
   path.write_bytes(b'\n'.join(canon(x)for x in (start,row,dict(stage='terminal',status='DETACHED_ARCHIVED_PANEL_PREFIX_NOT_NATIVE')))+b'\n');return audit(path)
  r=check(z);need(not r['complete']and not r['structural_parity']and r['counts']['source_cue/old']['free']==1,'no native qualification from archived single panel')
  bad={}
  for name in ('score_hash','physical_tick'):
   x=copy.deepcopy(z)
   if name=='score_hash':x['ranks'][0]['score_f32_sha256']='0'*64
   else:next(e for e in x['events']if e['stage']=='physical')['tick']=-999
   try:check(x)
   except (ValueError,RuntimeError)as e:bad[name]=str(e)
   else:raise RuntimeError('tampered actual archived prefix accepted '+name)
 r.update(detached_archived_fixture_only=True,adversarial_refusals=bad)
 with a.out.open('x')as f:json.dump(r,f,sort_keys=True,indent=2,allow_nan=False)
 print(json.dumps(r,sort_keys=True))
if __name__=='__main__':main()
