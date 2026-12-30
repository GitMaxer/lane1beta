#!/usr/bin/env python3
"""Independent streamed exact V23 vs old donor actual parity receipt audit."""
import argparse,base64,collections,hashlib,json,math
from pathlib import Path
import numpy as np
import audit_g11 as score_audit
from native_hmce_core_v23 import canon,sha,need
from run_native_v23_parity import MODES,plan

def typed(x):
 c=0
 if isinstance(x,dict):
  if {'b64','dtype','shape','sha256'}<=set(x):
   b=base64.b64decode(x['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(x['dtype']));need(sha(b)==x['sha256']and a.size==math.prod(x['shape'])and np.isfinite(a).all(),'actual typed tensor receipt');c+=1
  for v in x.values():c+=typed(v)
 elif isinstance(x,(tuple,list)):
  for v in x:c+=typed(v)
 return c

def audit(raw):
 need(sha(Path(score_audit.__file__).read_bytes())=='7c8e8287d651a2020673e274a89dd148a5bd71e6923de280208a967336964a2a','exact independent native score auditor')
 _,_,train,checks=plan();h=hashlib.sha256();start=None;terminal=None;parity={};restores={};groups=collections.defaultdict(lambda:dict(panels=[],nested=[],term=[],c=collections.Counter()));lines=0;n_tensors=0
 with raw.open('rb')as f:
  for l in f:
   need(l.endswith(b'\n'),'complete raw JSONL boundary');h.update(l);lines+=1;r=json.loads(l);st=r['stage'];n_tensors+=typed(r)
   if lines==1:
    need(st=='start' and r['seed']==4057 and r['modes']==list(MODES) and r['schedule']==train and r['checks']==checks and r['truth_teacher_only']is True,'fixed exposed mechanical parity plan');start=r;continue
   if st=='terminal':terminal=r;continue
   if st=='same_mode_parity':parity[r['mode']]=r;continue
   m,i=r.get('mode'),r.get('implementation');need(m in MODES and i in ('old','kernel_v23'),'exact independent parity groups');g=groups[m,i];body={k:v for k,v in r.items()if k not in ('mode','implementation')}
   if st=='parity_panel':
    n,_=score_audit.check_scores(r);g['c']['full_scores']+=n;g['c']['free']+=1;phys=[e for e in r['events']if e['stage']=='physical'];need(len(phys)==r['actual']['physical_ticks']and all(b['tick']==a['tick']+1 for a,b in zip(phys,phys[1:])),'actual consecutive physical frames');g['c']['physical_free_ticks']+=len(phys);g['panels'].append((r['tag'],r['source'],sha(canon(body))))
   elif st=='nested':
    z=r['receipt'];q=z['stage'];g['c'][q]+=1;g['nested'].append(sha(canon(z)))
    if q=='training':need(z['physical_ticks']==80 and z['expected_positions']==16 and z['lessons']==train,'actual 8 lesson teacher clock and source order')
    if q=='hmce_begin':need(z['source']in (train if z['train']else checks),'exact source provenance scope')
   elif st=='arm_terminal':g['term'].append(sha(canon(body)))
   elif st=='restored':need(r['owner']==start['owner']and r['W']==start['W']and r['rng']==start['rng']and r['clock']==0,'exact original owner/W/RNG/clock restored');restores[m,i]=True
   else:raise RuntimeError('unexpected receipt stage '+st)
 complete=bool(terminal and terminal.get('status')=='COMPLETE_ACTUAL_PARITY')
 if complete:
  need(set(groups)==set(restores)=={(m,i)for m in MODES for i in ('old','kernel_v23')}and set(parity)==set(MODES)and terminal['same_pristine']is True and terminal['release_permitted']is False,'four terminal complete parity arms')
  for m in MODES:
   a,b=groups[m,'old'],groups[m,'kernel_v23'];need(a==b and len(a['panels'])==20 and len(a['term'])==1 and a['c']['hmce_begin']==28 and a['c']['writer']==16 and a['c']['ca3_write']==8 and a['c']['relation_write']==8 and a['c']['relation_trace']==8 and a['c']['training']==1,'exact independently hashed all observed physical, source, writer, score, and bank parity')
   need([(t,k)for t,k,_ in a['panels']]==[(t,k)for t in ('pre','post')for k in checks]and parity[m]['exact']is True,'fixed complete pre/post panels')
 return dict(raw_sha=h.hexdigest(),lines=lines,typed_tensor_receipts=n_tensors,complete=complete,structural_parity=complete,counts={m+'/'+i:dict(g['c'])for (m,i),g in groups.items()},terminal=terminal,independent_efficacy=False,release_permitted=False)

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();r=audit(a.raw)
 with a.out.open('x')as f:json.dump(r,f,sort_keys=True,indent=2,allow_nan=False)
 print(json.dumps(r,sort_keys=True))
if __name__=='__main__':main()
