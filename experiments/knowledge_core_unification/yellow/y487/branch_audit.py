"""Independent actual owner native branch reconstruction. Recreate exact tree
weights from seed; neutral teaching on trained owner is 20 new verified
physical teaching ticks, separate from archived causal trials. No new carrier.
"""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import pair
from experiments.knowledge_core_unification.yellow.y451.event import branch_increment
from experiments.knowledge_core_unification.yellow.y485.online import make_plan,unpack
from experiments.knowledge_core_unification.yellow.y434.calibration import clocks
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from .run import SEEDS,get_policy

def audit(p,assets,policy_path):
 raw=p.read_bytes();x=json.loads(raw);seed=x['seed'];assert x['status']=='complete';torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);ticks=0
 try:
  if x['trained']:
   t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')];core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));ticks=clocks(core)[0]-t[0];assert ticks==20
  trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)];cs=pair(trees,pos);assert all(c.map_sha==d['map_sha'] and c.tree_sha==d['tree_sha'] for c,d in zip(cs,x['codecs']));policy=get_policy(assets,policy_path);w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);maxdiff=0.;reads=0;rows=[]
  for a in x['attempts']:
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f"held-{a['source']}",'patient'));packet=q.validate(m);plan=make_plan(packet.h().reshape(2,128),cs,packet_pin=packet.source_pin,policy_pin=policy.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5);assert plan.identity==a['plan']['identity'];rec=dict(source=a['source'],arms={})
   for mode,r in a['arms'].items():
    seen=np.zeros((2,128),bool);v=np.zeros((2,128),float);merr=0.;read_count=0
    for rr in r['records']:
     rc=rr['receipt'];tick=rc['decision']['tick'];assert rc['frame']['tick']==tick
     for z,dr in enumerate(rc['deliveries']):
      b=rc['decision']['batches'][z];row=rr['branch_rows'][z]
      if dr is None:assert row is None;continue
      assert row['tick']==[tick,tick] and row['raw_input']['sha']==dr['base']['sha'];assert np.array_equal(unpack(row['raw_input']),unpack(dr['base']))
      if not np.any(unpack(dr['realized'])>0):assert rc['readback'][z] is None;continue
      try:actual=branch_increment(trees[z],row)[list(cs[z].actual_branches)]
      except ValueError:
       assert rc['readback'][z] is None;continue
      assert rc['readback'][z] is not None;dd=float(np.max(abs(actual-np.asarray(rc['readback'][z]))));assert dd<=1e-14;maxdiff=max(maxdiff,dd);merr=max(merr,dd);reads+=1;read_count+=1
      if rc['qualified'][z]:
       ba=plan.batches[z][b]
       for i,j in zip(ba.positions,ba.branches,strict=True):assert not seen[z,i];seen[z,i]=True;v[z,i]=actual[j]/plan.scale
    if mode!='stock_shadow':
     h=packet.h().reshape(2,128);e=float(np.max(abs(v-h)));rr=r['field'];assert rr['observed_positive']==int(seen.sum()) and rr['required_positive']==int((h>0).sum()) and abs(rr['max_error']-e)<=1e-14
     if rr['status']=='qualified_support_assisted':assert np.array_equal(seen,h>0) and e<=1e-4 and np.array_equal(v,np.asarray(rr['values']))
     else:assert rr['values'] is None
    rec['arms'][mode]=dict(nonzero_actual_branch_reads=read_count,max_readback_delta=merr)
   rows.append(rec)
  return dict(seed=seed,raw_sha=sha256(raw).hexdigest(),tree_map_sha=[c.map_sha for c in cs],recreated_teaching_ticks=ticks,actual_branch_reads=reads,max_readback_delta=maxdiff,records=rows)
 finally:core.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--policy',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[audit(a.directory/f'{s}.json',a.assets,a.policy) for s in SEEDS];a.out.write_text(json.dumps(rows,allow_nan=False,separators=(',',':'))+'\n');print(sum(r['recreated_teaching_ticks'] for r in rows),sum(r['actual_branch_reads'] for r in rows),max(r['max_readback_delta'] for r in rows))
if __name__=='__main__':main()
