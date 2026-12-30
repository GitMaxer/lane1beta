#!/usr/bin/env python3
"""Detached historical controls and synthetic chart receipt adversarial fixture.
Never an actual V20 owner, never an efficacy validation."
"""
import argparse,base64,copy,gzip,hashlib,io,json,tempfile
from pathlib import Path
import numpy as np,torch
from audit_source_chart_v20 import audit,ARMS
from source_chart_v20 import Chart
from replay_chart_v20_detached import Parts,PARTS,RAW,sha_file,tensor

def require(c,m):
 if not c:raise RuntimeError(m)
def emit(f,x):f.write((json.dumps(x,sort_keys=True)+'\n').encode())
def cap(q):
 b=q.numpy().tobytes();return dict(b64=base64.b64encode(b).decode(),dtype='float32',shape=[64],sha256=hashlib.sha256(b).hexdigest())
def main():
 p=argparse.ArgumentParser();p.add_argument('--donor',type=Path,required=True);p.add_argument('--vocab',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=a.donor;pf=d/'preflight-4057.json';old=json.loads((d/'audit-4057.json').read_text());h=hashlib.sha256();start=begin=source=None
 require(all(sha_file(d/n)==v for n,v in PARTS.items()),'immutable historical raw parts')
 with tempfile.TemporaryDirectory(prefix='v20-audit-fixture-')as tmp:
  pp=Path(tmp)/'historical-controls.gz';
  with gzip.GzipFile(fileobj=io.BufferedReader(Parts(d)))as f,gzip.open(pp,'wb',compresslevel=1)as out:
   for l in f:
    h.update(l);x=json.loads(l)
    if x['stage']=='start':start=dict(x,arms=ARMS);emit(out,start)
    elif x.get('arm')in ('source_cue','common_cue_sham'):
     out.write(l)
     if x['arm']=='source_cue'and begin is None and x['stage']=='hmce_begin'and x['train']:begin=x
     elif begin is not None and source is None and x['arm']=='source_cue'and x['stage']=='source_transport'and x['source']==begin['source']:source=x
    elif x['stage']=='terminal':emit(out,dict(stage='terminal',status='PARTIAL_HISTORICAL_CONTROL_FIXTURE'))
  require(h.hexdigest()==RAW,'exact original complete actual raw')
  r=audit(pp,pf,a.vocab);require(not r['complete']and not r['structural_errors']and not r['chart_counts'],'historical control-only partial; never qualification')
  canonical=json.loads(json.dumps(r,allow_nan=False));require(all(canonical['metrics'][m]==old['metrics'][m]and canonical['dose'][m]==old['dose'][m]for m in ('source_cue','common_cue_sham')),'historical exact independent metrics and doses')
  fixture=dict(detached_historical_control_fixture=True,native_owner_allocated=False,metrics_and_dose_exact=True,raw_fixture_sha=r['raw_sha'],totals=r['totals'])
  # Build a deliberately synthetic chart receipt around ONE actual historical q;
  # no native event or score is attached; auditor must never report complete.
  m='factorized_adaptive';c=Chart(('Alice','Daniel','James','Sophie'),m);q=tensor(source['input']);k=tuple(begin['source_witness']['key']);y,meta=c.transport(q,k,training=True)
  b=dict(begin,arm=m);z=dict(stage='source_transport',arm=m,mode=m,source=b['source'],input=source['input'],delivered=cap(y),training_scope=True,preparation_ordinal=1,chart_observation=True,**meta)
  path=Path(tmp)/'synthetic-prefix.jsonl'
  def check(records):
   with path.open('wb')as f:
    for r in (start,*records,dict(stage='terminal',status='SYNTHETIC_PARTIAL_NOT_NATIVE')):emit(f,r)
   return audit(path,pf,a.vocab)
  k0=check((b,z));require(not k0['complete']and not k0['structural_pass']and k0['chart_counts']=={m:1},'synthetic prefix auditable but never native qualification')
  bad={}
  for name,change in (('false_first_obs',{'chart_observation':False}),('foreign_source',{'source':'unknown-sender'}),('wrong_ordinal',{'preparation_ordinal':2}),('forged_state',{'state_after':'0'*64}),('wrong_tensor_shape',{'input':dict(z['input'],shape=[8,8])}),('held_scope',{'training_scope':False})):
   try:check((b,dict(z,**change)))
   except (RuntimeError,ValueError,KeyError)as e:bad[name]=str(e)
   else:raise AssertionError('adversarial chart receipt accepted '+name)
  fixture.update(synthetic_chart_prefix=True,synthetic_adversarial_refusals=bad,synthetic_adversarial_count=len(bad))
 with a.out.open('x')as f:json.dump(fixture,f,indent=2,sort_keys=True,allow_nan=False)
 print(json.dumps(fixture,sort_keys=True))
if __name__=='__main__':main()
