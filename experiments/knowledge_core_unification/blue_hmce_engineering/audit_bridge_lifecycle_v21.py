#!/usr/bin/env python3
"""Rebuild frozen V21 from recorded raw source bytes alone. No panel generator.
Independent receipts, not independent efficacy or native validation.
"""
import argparse,base64,gzip,json
from pathlib import Path
import numpy as np
from bridge_lifecycle_v21 import BridgeLifecycleV21,Registry,LifecycleConfig,Source,canon,sha,require

def load_source(r):
 raw=base64.b64decode(r['raw_b64'],validate=True);require(sha(raw)==r['source_sha'if 'source_sha'in r else 'raw_sha'],'actual source raw byte hash');return Source(r['source_id'],r['revision'],raw,r['split'],r['category'],r['window'],r['task'])
def reconstruct(snap,callback=None):
 require(snap['sha256']==sha(canon({k:v for k,v in snap.items()if k!='sha256'})),'exact archived snapshot digest');config=LifecycleConfig(**snap['config']);r=snap['registry'];reg=Registry(tuple((i,s,tuple(g))for i,s,g in r['groups']),r['windows']);m=BridgeLifecycleV21(reg,config);rows=[load_source(x)for x in snap['sources']];n=max(x.window for x in rows)+1
 for w in range(n):
  x=m.observe_window([s for s in rows if s.window==w],w);require(canon(x)==canon(snap['decisions'][w]),'exact decision and control receipts replay')
  if callback:callback(m,w,x)
 require(m.verify_snapshot(snap),'exact reconstructed entire archived source/map model snapshot');return m

def audit(full,summary):
 comp=full.read_bytes();raw=gzip.decompress(comp);d=json.loads(raw);s=json.loads(summary.read_text());require(s['full_receipt_raw_sha']==sha(raw) and s['full_receipt_gzip_sha']==sha(comp),'full archived raw/gzip SHA');qraw=base64.b64decode(d['native_vector_b64'],validate=True);q=np.frombuffer(qraw,dtype='<f4');require(sha(qraw)==d['native_vector_sha'],'actual immutable native64 bytes');held=[load_source(x)for x in d['held_source_receipts']];n=0
 def callback(m,w,r):
  nonlocal n
  source=[x for x in held if x.window==w];z=m.diagnostic(source,q);p=d['windows'][w];require(canon(z['metrics'])==canon(p['diagnostic'])and z['model_state_after']==p['snapshot_sha'] and z['native_vector_sha']==d['native_vector_sha'],'exact held diagnostic replay without admission');n+=len(source)
 m=reconstruct(d['model_snapshot'],callback);weak=reconstruct(d['weakening_stress']['snapshot']);require(weak.snapshot()['sha256']==d['weakening_stress']['snapshot_sha'] and weak.snapshot()['decisions'][-1]['decisions']['kind:B_to_A']['after']['status']=='WEAKENED','exact separate raw CAL near-margin replay');require(n==len(held) and not ({s.source_id for s in held}&{x['source_id']for x in d['model_snapshot']['sources']}),'held source inventory not admitted');return dict(raw_sha=sha(raw),gzip_sha=sha(comp),main_snapshot_sha=m.snapshot()['sha256'],weaken_snapshot_sha=weak.snapshot()['sha256'],main_admitted=len(d['model_snapshot']['sources']),main_independent_held_read=n,main_windows=len(d['windows']),weaken_admitted=len(d['weakening_stress']['snapshot']['sources']),exact_decisions='PASS',exact_held_metrics='PASS',exact_snapshot='PASS',native_updates=0,release_permitted=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--full',required=True,type=Path);p.add_argument('--summary',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();d=audit(a.full,a.summary);a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n');print(json.dumps(d,sort_keys=True))
