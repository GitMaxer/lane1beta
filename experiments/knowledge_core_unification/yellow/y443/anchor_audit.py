"""Independent receipt replay for neutral-anchor calibration + native outcomes."""
from copy import deepcopy
from pathlib import Path
import argparse,json
import numpy as np
from experiments.knowledge_core_unification.yellow.y434.calibration import allocate_anchor,ANCHOR
from ziwago.organism.trainer_handoff import data_sha256
from .prep_audit import audit as native_audit

def audit(doc):
 out=native_audit(doc);out['anchors']={};out['comparator']={}
 for phase,a in doc['anchors'].items():
  assert a['anchor']==ANCHOR and a['rollback_exact'];assert a['physical_ticks']==len(a['rows']);target=[]
  c=deepcopy(a['rows'])
  for i,r in enumerate(c):
   r['clocks']=[tuple(t) for t in r['clocks']];assert tuple(r['clocks'][0])==(a['start'][0]+i,a['start'][1]+i);assert tuple(r['clocks'][1])==(a['start'][0]+i+1,a['start'][1]+i+1)
   current=[None,None]
   assert set(r['local'])==set(map(str,r['active']))
   for z,v in r['local'].items():
    if 'gap' not in v:assert v['target'] is None;continue
    gap=np.array(v['gap']);slope=np.array(v['slope']);eligible=np.array(v['eligible_mask'],bool);spike=eligible&(gap>0)
    assert int(spike.sum())==v['base_spikes']==v['actual_spikes']
    check=allocate_anchor(gap,slope,eligible,spike);assert check['target']==v['target'] and check['can_on']==v['can_on'] and check['must_on']==v['must_on']
    assert check['anchor_tonic_l1']==v['anchor_tonic_l1'];current[int(z)]=v['target']
   target.append(current)
  assert target==a['targets'];assert data_sha256(c)==a['receipt_sha']
  out['anchors'][phase]=dict(targets=target,physical_ticks=a['physical_ticks'],source_free=True,replay_exact=True)
  stats=dict(attempts=0,local_calls=0,admitted=0,refused=0,spikes=0,events=0,tonic_l1=0.,max_margin_error=0.,max_count_error=0)
  for rec in doc['read'][phase]:
   assert rec['baseline_sha']==a['baseline_sha'] and rec['rng_sha']==a['rng_sha'] and rec['anchor_receipt_sha']==a['receipt_sha'] and rec['anchor_targets']==target
   if not rec['arm'].endswith('comp'):continue
   stats['attempts']+=1
   for i,r in enumerate(rec['rows']):
    stats['events']+=r['current_events']
    for z,o in r['pyramidal'].items():
     v=o['local'];stats['local_calls']+=1;assert v['anchor_target']==target[i][int(z)]
     if v.get('admitted_mask'):
      assert v['actual_count']==v['predicted_count']==v['anchor_target'];stats['admitted']+=1
     else:stats['refused']+=1;assert float(v['tonic_l1_actual'])==0.
     stats['tonic_l1']+=v['tonic_l1_actual'];stats['spikes']+=v['actual_count'];stats['max_margin_error']=max(stats['max_margin_error'],v.get('max_margin_error',0.));stats['max_count_error']=max(stats['max_count_error'],v.get('prediction_count_error',0))
  out['comparator'][phase]=stats
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(audit(json.loads(a.input.read_text())),indent=2,allow_nan=False)+'\n')
