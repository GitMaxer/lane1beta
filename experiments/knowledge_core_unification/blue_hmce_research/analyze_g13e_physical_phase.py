#!/usr/bin/env python3
"""Posttest actual nonzero zonal spikes by prep/decision phase with exact source pair joins; no owner or tuning."""
import argparse,base64,collections,hashlib,json,statistics
from pathlib import Path
import numpy as np

def tensor(x):
 b=base64.b64decode(x['b64'],validate=True)
 assert hashlib.sha256(b).hexdigest()==x['sha256']
 a=np.frombuffer(b,dtype=np.dtype(x['dtype'])).reshape(x['shape']);assert np.isfinite(a).all();return a

def physical(r):
 out=[];prep=0;ordinal=collections.Counter()
 for e in r['events']:
  if e['stage']!='physical':continue
  sp,mesh=tensor(e['spikes']),tensor(e['mesh']);assert sp.ndim==3 and sp.shape[:2]==(4,1)
  if e['prep']:prep+=1;phase='prep_'+str(prep)
  else:
   pos=e['position'];assert pos is not None;ordinal[pos]+=1;phase='decision_'+str(pos)+'_frame_'+str(ordinal[pos])
  out.append(dict(phase=phase,tick=e['tick'],nonzero_spikes=int(np.count_nonzero(sp)),nonzero_spikes_by_zone=[int(np.count_nonzero(sp[i]))for i in range(4)],nonzero_mesh=int(np.count_nonzero(mesh)),spike_sha=e['spikes']['sha256'],mesh_sha=e['mesh']['sha256'],input_sha=e['input']['sha256'],active=e['active']))
 return out

def geom(r):
 p=r.get('read_route_proof',{});l=p.get('source_ledger_route',{})
 return dict(proof_qualified=bool(p.get('qualified')),typed_cleanup=bool(p.get('typed_cleanup')),physical_order=p.get('physical_order'),expected_rows=l.get('expected_rows'),decoder_sum_sha=p.get('decoder_sum_sha'),ledger_sha=l.get('ledger_sha'),actual_pole_q=[x['sha256']for x in r['prep_options'][0]['actual_poles']]if r.get('prep_options')else None,actual_motor_sha=r['prep_options'][0]['native_derived_motor']['sha256']if r.get('prep_options')else None)

def summary(v):
 return dict(n=len(v),nonzero_spikes_med=statistics.median(x['nonzero_spikes']for x in v),nonzero_spikes_min=min(x['nonzero_spikes']for x in v),nonzero_spikes_max=max(x['nonzero_spikes']for x in v),nonzero_mesh_med=statistics.median(x['nonzero_mesh']for x in v),frames_with_any_spikes=sum(x['nonzero_spikes']>0 for x in v),zone_med=[statistics.median(x['nonzero_spikes_by_zone'][i]for x in v)for i in range(4)])

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h=hashlib.sha256();panels={};training=[];terminal=None
 with a.raw.open('rb') as f:
  for l in f:
   h.update(l);r=json.loads(l);st=r['stage']
   if st=='panel':
    p0=physical(r);g=geom(r);on=[x for x in p0 if x['phase'].startswith('decision_0_')];assert len(on)==len(r['receipts'][0]['physical_frame_ticks']) and[x['tick']for x in on]==r['receipts'][0]['physical_frame_ticks'];panels[r['arm'],r['key']]=dict(arm=r['arm'],key=r['key'],split=r['split'],source_geometry=g,physical=p0,first_eventful=bool(r['ranks'][0]['eventful']),committed_read=bool(r['committed_first_read']),qualified_physical_authority=r['qualified_physical_authority'],qualified_route=r['qualified_route'],finish_reason=r['actual']['finish_reason'],exact=r['exact'],read_sha=r['committed_first_read']['read_sha']if r['committed_first_read']else None)
   elif st=='lesson_complete':training.append(dict(arm=r['arm'],wave=r['wave'],lesson=r['lesson'],key=r['key'],physical=physical(r),actual_ticks=r['actual_ticks'],W_sum=sum(x['actual_applied_norm']for x in r['writer_receipts'])))
   elif st=='terminal':terminal=r['status']
 assert terminal
 by=collections.defaultdict(list);pairs=[];train_by=collections.defaultdict(list)
 for (arm,k),r in panels.items():
  by[arm].append(r)
  if arm.endswith('_natural')and ('baseline_ordered',k)in panels:
   ref=panels['baseline_ordered',k];g,h0=r['source_geometry'],ref['source_geometry'];pre=[x['input_sha']for x in r['physical']if x['phase'].startswith('prep_')];pre0=[x['input_sha']for x in ref['physical']if x['phase'].startswith('prep_')]
   pairs.append(dict(arm=arm,key=k,same_actual_selected_rows=g['expected_rows']==h0['expected_rows']and g['proof_qualified']and h0['proof_qualified'],same_order=g['physical_order']==h0['physical_order'],same_decoder_sum=g['decoder_sum_sha']==h0['decoder_sum_sha'],same_ledger=g['ledger_sha']==h0['ledger_sha'],same_pole_and_motor=g['actual_pole_q']==h0['actual_pole_q']and g['actual_motor_sha']==h0['actual_motor_sha'],same_actual_prep_inputs=pre==pre0,before_eventful=ref['first_eventful'],after_eventful=r['first_eventful'],first_frame_before_spikes=next(x['nonzero_spikes']for x in ref['physical']if x['phase']=='decision_0_frame_1'),first_frame_after_spikes=next(x['nonzero_spikes']for x in r['physical']if x['phase']=='decision_0_frame_1')))
 for r in training:
  for x in r['physical']:train_by[r['arm'],r['wave'],x['phase']].append(x)
 result={}
 for arm,rs in by.items():
  phase=collections.defaultdict(list)
  for r in rs:
   for e in r['physical']:phase[e['phase']].append(e)
  pair=[x for x in pairs if x['arm']==arm];cols=['same_actual_selected_rows','same_order','same_decoder_sum','same_ledger','same_pole_and_motor','same_actual_prep_inputs','before_eventful','after_eventful']
  result[arm]=dict(panels=len(rs),ledger_proof_qualified=sum(x['source_geometry']['proof_qualified']for x in rs),physical_authority=sum(x['qualified_physical_authority']for x in rs),eventful_first=sum(x['first_eventful']for x in rs),committed_first=sum(x['committed_read']for x in rs),finish_reasons=dict(collections.Counter(x['finish_reason']for x in rs)),phase={k:summary(v)for k,v in sorted(phase.items())},paired_baseline=len(pair),paired_exact_fields={k:sum(x[k] for x in pair)for k in cols}if pair else None)
 tr={}
 for (arm,w,phase),v in sorted(train_by.items()):tr.setdefault(arm,{}).setdefault(str(w),{})[phase]=summary(v)
 out=dict(raw_sha256=h.hexdigest(),terminal=terminal,arms=result,actual_training_phases=tr,pairs=pairs,panels=list(panels.values()),claim_boundary='Exact received physical spike tensor nonzero counts and source joins; association with trained owner/phase, not causal AHP/neuromodulation attribution or proof of hidden knowledge. No fresh owner.')
 a.out.write_text(json.dumps(out,sort_keys=True,separators=(',',':'))+'\n');print(json.dumps(dict(terminal=terminal,arms=result),sort_keys=True))
if __name__=='__main__':main()
