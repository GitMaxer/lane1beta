#!/usr/bin/env python3
"""Controlled exact literal-source schema expansion, no native owner."""
import argparse,gzip,json
from pathlib import Path
from itertools import product
import numpy as np
from expandable_property_chart_v25 import *
from run_bridge_lifecycle_v21 import registry,name
STATES=(('metal',2,'smooth'),('wood',8,'rough'),('stone',12,'rough'),('cloth',2,'smooth'))
COUNTS=(2,2,3,3,4,4)
def panel(reg,w):
 train=[];held=[]
 for i,sp,g in reg.groups:
  if i!=w:continue
  for c,index,ori in product(range(2),range(COUNTS[w]),range(2)):
   kind,mass,texture=STATES[index]
   def entity(ref):return f'{name(ref)} ref {ref} mass {mass} tags {kind} {texture}'
   x,y=entity(g[ori]),entity(g[1-ori]);line=f'{x} sent a parcel to {y}.'if sp!='heldout'else f'{y} received a parcel from {x}.'
   raw=f'{CONTEXTS[c]} file: {line} Report the {"recipient"if ori else"sender"} mass.'.encode();require(parse(raw)is not None,'actual source grammar');z=Source('v25-'+sha(raw)[:32],0,raw,sp,'controlled_property_expansion',w,'mass');(held if sp=='heldout'else train).append(z)
 return tuple(train),tuple(held)
def serial(s):return dict(source_id=s.source_id,revision=s.revision,raw_b64=base64.b64encode(s.raw).decode(),raw_sha=s.digest,split=s.split,category=s.category,window=s.window,task=s.task)
def run():
 reg=registry();c=ExpandableChart(reg);q=np.random.default_rng(2501).normal(size=64).astype(np.float32);out=[];all_source=[];stable=None;old_descriptors=None
 for w in range(6):
  train,held=panel(reg,w);r=c.observe(train,w);d=c.diagnostic(held,q);require(d['native_vector_sha']==sha(q.tobytes()),'exact native64 passthrough')
  if w==1:
   stable=c.snapshot();old_descriptors=[c.descriptor(m)for m in c._windows[0]]
  if w>1:
   require([c.descriptor(m)for m in c._windows[0]]==old_descriptors,'all actually observed old descriptor hashes and identity coords exact after expansion')
   for f in FAMILIES:
    for k in ('A_to_B','B_to_A'):
     now=c.snapshot()['map_hash'][f][k];old=stable['map_hash'][f][k];require(all(now[l]==v for l,v in old.items()),'all originally qualified operators exact across growth')
  out.append(dict(window=w,source_admission=r,metrics=d['metrics'],snapshot_sha=d['snapshot_sha'],capacity=c.capacity(),old_descriptor_parity=None if w<=1 else True));all_source.extend(serial(x)for x in (*train,*held))
 s=c.snapshot();require(s['slots']['kind']==['metal','wood','stone','cloth']and s['slots']['texture']==['rough','smooth'],'stable independent local expansion')
 require('stone'in s['map_hash']['kind']['A_to_B']and 'stone'in s['map_hash']['kind']['B_to_A']and 'cloth'not in s['map_hash']['kind']['A_to_B']and 'cloth'in s['map_hash']['kind']['B_to_A'],'qualified new disjoint bridge, ambiguous A→B abstains, B→A valid separately')
 require(c.capacity()['local_internal_reserved_dim']>64,'wider reserved internal domain separate from native64')
 return dict(scope='controlled literal property expansion on disjoint FIT/CAL/held source families; no actual native gain or token output',registry=asdict(reg),config=asdict(c.config),native_q_b64=base64.b64encode(q.tobytes()).decode(),native_q_sha=sha(q.tobytes()),windows=out,source_receipts=all_source,final_snapshot=s,old_descriptor_parity=True,release_permitted=False,native_updates=0)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--full',required=True,type=Path);a=p.parse_args();d=run();data=canon(d);a.full.write_bytes(gzip.compress(data,compresslevel=9,mtime=0));res={k:v for k,v in d.items()if k not in ('source_receipts','final_snapshot')};res.update(source_count=len(d['source_receipts']),snapshot_sha=d['final_snapshot']['sha256'],full_raw_sha=sha(data),full_gzip_sha=sha(a.full.read_bytes()));a.out.write_text(json.dumps(res,sort_keys=True,indent=2,allow_nan=False)+'\n');print(json.dumps([(x['window'],x['source_admission']['details']['kind']['slots'],x['source_admission']['details']['kind']['active_A_to_B'],x['source_admission']['details']['kind']['active_B_to_A'])for x in d['windows']]))
if __name__=='__main__':main()
