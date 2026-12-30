#!/usr/bin/env python3
"""Controlled exact V7 grammar source windows; no real native or teacher data."""
from __future__ import annotations
import argparse,json,math,base64,gzip
from pathlib import Path
from itertools import product
import numpy as np
from bridge_lifecycle_v21 import *
LAWS=('contextual','contextual','linear_null','linear_null','global','global')
MASSES=(2,4,6,8);KINDS=('metal','wood');TEXTURES=('smooth','rough')

def registry(windows=6):
 return Registry(tuple((w,s,(f'R{12*w+4*i+2*j:02d}',f'R{12*w+4*i+2*j+1:02d}'))for w in range(windows)for i,s in enumerate(SPLITS)for j in range(2)),windows)
def name(ref):
 i=int(ref[1:]);return 'Person'+chr(97+i//26)+chr(97+i%26)
def property_values(law,c,state):
 a,sub=divmod(state,2);kind=a^c if law=='contextual'else a^sub if law=='linear_null'else a
 return MASSES[state],KINDS[kind],TEXTURES[a] # stable independent quantitative→texture law

def row(w,split,g,context,state,orientation,law,*,query=None,template=0):
 # The prompt contains both observed properties for both entities; no hidden
 # desired output is constructed or exposed anywhere in this experiment.
 query=orientation if query is None else query
 def entity(ref):
  mass,kind,texture=property_values(law,context,state)
  return f'{name(ref)} ref {ref} mass {mass} tags {kind} {texture}'
 a,b=(entity(g[orientation]),entity(g[1-orientation]));body=f'{a} sent a parcel to {b}.'if template==0 else f'{b} received a parcel from {a}.';raw=f'{CONTEXTS[context]} file: {body} Report the {"recipient"if query else"sender"} mass.'.encode();require(parse(raw)is not None,'exact frozen V7 grammar');return Source('v21-'+sha(raw)[:32],0,raw,split,'controlled_property_observation',w,'mass')
def panel(reg,w,law):
 train=[];held=[]
 for i,split,g in reg.groups:
  if i!=w:continue
  for c,state,ori in product(range(2),range(4),range(2)):
   # Independent FIT/CAL/held groups; query/role repeats dedup property votes.
   z=row(w,split,g,c,state,ori,law,template=1 if split=='heldout'else 0)
   (held if split=='heldout'else train).append(z)
 return tuple(train),tuple(held)
def weakening_stress():
 # Exploratory boundary fixture selected by a detached calibration-mask search,
 # NOT independent confirmatory evidence. Freeze mask before exact raw replay.
 # No heldout source is consumed/diagnosed; held registry third window uses
 # virgin R72..75, distinct from six-window diagnostic held families.
 reg0=registry(3);reg=Registry(tuple((w,s,(f'R{72+2*(i%2):02d}',f'R{73+2*(i%2):02d}'))if w==2 and s=='heldout'else(w,s,g)for i,(w,s,g)in enumerate(reg0.groups)),3)
 model=BridgeLifecycleV21(reg,LifecycleConfig(windows=3));mask={(0,0,1),(0,0,2),(1,0,2),(1,1,2)};cal_groups=sorted(g for w,s,g in reg.groups if w==2 and s=='cal');rows=[];altered=[]
 for w in (0,1):model.observe_window(panel(reg,w,'contextual')[0],w)
 for s in panel(reg,2,'contextual')[0]:
  ms=measurements(s);m=ms[0];k=(cal_groups.index(m.group),CONTEXTS.index(m.situation),MASSES.index(int(m.mass)))if s.split=='cal' else None
  if k in mask:
   old=s.raw;raw=old.replace(b'tags metal ',b'tags wood ')if b'tags metal 'in old else old.replace(b'tags wood ',b'tags metal ');s=replace(s,raw=raw,source_id='v21-'+sha(raw)[:32]);require(parse(raw)is not None and raw!=old,'actual changed raw CAL observed property bytes');altered.append(dict(original_sha=sha(old),changed_sha=sha(raw),mask_coordinate=k,raw_b64=base64.b64encode(raw).decode()))
  rows.append(s)
 out=model.observe_window(rows,2);z=out['decisions']['kind:B_to_A'];require(z['after']['status']=='WEAKENED'and z['after']['strength']==model.config.weakened_strength and z['incumbent_cal']['weakenable'],'actual CAL near-margin weaken branch')
 return dict(scope='exploratory targeted calibration stress (mask selected from detached search); exact raw source replay, not independent efficacy',mask=sorted(mask),changed_cal_sources=altered,decision=z,other_states={k:v['after']for k,v in out['decisions'].items()},source_receipts=out['source_receipts'],snapshot_sha=model.snapshot()['sha256'],snapshot=model.snapshot(),held_consumed=0,native_updates=0)

def run():
 reg=registry();model=BridgeLifecycleV21(reg);q=np.random.default_rng(21601).normal(size=64).astype(np.float32);results=[];held_manifest=[]
 for w,law in enumerate(LAWS):
  rows,held=panel(reg,w,law);admit=model.observe_window(rows,w);diag=model.diagnostic(held,q);require(diag['native_vector_sha']==sha(q.tobytes())and diag['model_state_before']==diag['model_state_after'],'exact immutable native64 and read-only diagnostic');held_manifest.extend(dict(source_id=s.source_id,raw_b64=base64.b64encode(s.raw).decode(),raw_sha=s.digest,revision=s.revision,split=s.split,window=w,category=s.category,task=s.task,group=pair_group(s.raw))for s in held)
  results.append(dict(window=w,controlled_law=law,actual_source_admission=admit['source_admission'],states={k:v['after']for k,v in admit['decisions'].items()},actions={k:v['actions']for k,v in admit['decisions'].items()},capacity=admit['capacity'],diagnostic=diag['metrics'],snapshot_sha=diag['model_state_after']))
 return dict(scope='controlled exact literal source property law, independent FIT/CAL/held ref families; no actual native gain/owner/teacher; unknown held ref diagnostic only',law_sequence=LAWS,windows=results,held_source_receipts=held_manifest,model_snapshot=model.snapshot(),weakening_stress=weakening_stress(),native_vector_b64=base64.b64encode(q.tobytes()).decode(),native_vector_sha=sha(q.tobytes()),actual_native_source_note='G13d source-only 12 events has no prospective independent repeated property FIT/CAL drift windows; not admitted or scored as native V21 evidence',release_permitted=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--full',required=True,type=Path);a=p.parse_args();d=run();data=canon(d);a.full.write_bytes(gzip.compress(data,compresslevel=9,mtime=0));w=d['windows'];out=dict(scope=d['scope'],law_sequence=d['law_sequence'],windows=w,model_snapshot_sha=d['model_snapshot']['sha256'],full_receipt_raw_sha=sha(data),full_receipt_gzip_sha=sha(a.full.read_bytes()),held_sources=len(d['held_source_receipts']),weakening_stress={k:v for k,v in d['weakening_stress'].items()if k!='snapshot'},actual_native_source_note=d['actual_native_source_note'],release_permitted=False);a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print([(x['window'],x['controlled_law'],[(k,v['status'])for k,v in x['states'].items()])for x in w])
