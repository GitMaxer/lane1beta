#!/usr/bin/env python3
"""Independent exact source-byte replay of all V25 transactions/diagnostics."""
import argparse,gzip,json,base64
from pathlib import Path
import numpy as np
from expandable_property_chart_v25 import *
def audit(p):
 raw=gzip.decompress(p.read_bytes());z=json.loads(raw);reg=Registry(tuple((int(w),split,tuple(g))for w,split,g in z['registry']['groups']),int(z['registry']['windows']));m=ExpandableChart(reg,Config(**z['config']));q=np.frombuffer(base64.b64decode(z['native_q_b64'],validate=True),dtype='<f4').copy();require(q.shape==(64,)and sha(q.tobytes())==z['native_q_sha'],'exact untouched native64 fixture')
 by={};seen=set()
 for r in z['source_receipts']:
  b=base64.b64decode(r['raw_b64'],validate=True);require(sha(b)==r['raw_sha']and r['source_id']not in seen,'exact raw independent source bytes');seen.add(r['source_id']);s=Source(r['source_id'],r['revision'],b,r['split'],r['category'],r['window'],r['task']);by.setdefault(s.window,[]).append(s)
 rows=[];old=None
 for w,prior in enumerate(z['windows']):
  train=[s for s in by[w]if s.split in ('fit','cal')];held=[s for s in by[w]if s.split=='heldout'];r=m.observe(train,w);d=m.diagnostic(held,q)
  require(canon(r)==canon(prior['source_admission'])and canon(d['metrics'])==canon(prior['metrics'])and d['snapshot_sha']==prior['snapshot_sha']and canon(m.capacity())==canon(prior['capacity']),'exact same window raw replay/independent diagnostics')
  if w==1:old=[m.descriptor(x)for x in m._windows[0]]
  if w>1:require(old==[m.descriptor(x)for x in m._windows[0]],'old descriptor exact across expansions')
  rows.append(dict(window=w,fit_cal=len(train),held=len(held),snapshot=d['snapshot_sha']))
 require(canon(m.snapshot())==canon(z['final_snapshot']),'exact final model and source receipts');return dict(raw_sha=sha(raw),gzip_sha=sha(p.read_bytes()),windows=rows,source_count=len(seen),snapshot_sha=m.snapshot()['sha256'],exact_replay=True,native_owner_allocated=False,native_updates=0,release_permitted=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();r=audit(a.raw);a.out.write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n');print(json.dumps(r,sort_keys=True))
