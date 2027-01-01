"""Independent native tree reconstruction, exact common-dose current input and simplex closure audit.
Replays only the neutral teaching for the trained owner (separate tick count).
All physical observations are the original archived current pre/post receipts.
"""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y427.authority import QualifiedPacket
from ..y434.calibration import clocks
from ..y440.exact import allocate
from ..y451.event import branch_increment
from ..y473.sparse_codec import pair
from ..y483.adapter import pre_features
from ..y485.online import make_plan,audit,compare_strict,digest,unpack,event_pair,unpair
from ..y436.minimax_schedule import PacketPin
from ..y499.simplex import build,transport,reconstruct
from .run import SEEDS,get_policy
from . import route as real_route
from ..y485.online import begin
from ..y505.lattice import exact
from fractions import Fraction as F
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair

def same(a,b):return digest(a)==digest(b)
def run(path,assets,seal):
 raw=path.read_bytes();doc=json.loads(raw);seed=doc['seed'];assert seed in SEEDS and doc['status']=='complete' and len(doc['attempts'])==4
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);teaching=0
 try:
  if doc['trained']:
   t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')];core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));teaching=clocks(core)[0]-t[0];assert teaching==20
  ts=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)];cs=pair(ts,pos);assert all(same(asdict(c),d) for c,d in zip(cs,doc['codecs'],strict=True));pol=get_policy(assets,seal);assert pol.identity==doc['policy_pin'];m=Memory.acquire(world(seed+20000,12).body,('sense',),width=256,seed=seed)
  warm=doc['warmup'];assert len(warm)==8;start=warm[-1]['tick'];assert [f['tick'] for f in warm]==list(range(start-7,start+1));wh=[list(event_pair(f,f['tick'])) for f in warm]
  out=[];total=0;reads=0;delta=0.;baseline=None
  for i,rec in enumerate(doc['attempts']):
   assert rec['source']==i and set(rec['representations'])=={'fp32','real'}
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient'));packet=q.validate(m);pin=PacketPin.capture(q,m);sp=build(q,m);assert packet.h_sha==rec['field_sha'] and packet.source_pin==rec['source_pin'] and same(asdict(sp),rec['simplex']);record=dict(source=i,field_sha=packet.h_sha,source_pin=packet.source_pin,representations={})
   for rep,rr in rec['representations'].items():
    drive=transport(sp,q,m,pin);plan=make_plan(drive,cs,packet_pin=packet.source_pin,policy_pin=pol.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5);assert same(asdict(plan),rr['plan']) and set(rr['arms'])=={'correct','sham'}
    ro=dict(batches=sum(map(len,plan.batches)),planned_positive=int((drive>0).sum()),arms={});replays={}
    for mode,r in rr['arms'].items():
     assert r['mode']==mode and r['start']==[start,start]
     if baseline is None:baseline=r['baseline']
     assert r['baseline']==baseline
     hist=wh.copy();seen=np.zeros((2,128),bool);v=np.zeros((2,128),float);false=pred=rcount=0;real_spent=F(0);nominal_error=F(0);new_calls=0;state=begin(plan,start);real_records=[]
     for row in r['records']:
      recp=row['receipt'];tick=recp['decision']['tick'];pre=row['pre'];assert pre['clock']==[tick-1,tick-1] and pre['history']==hist[-8:];ev=event_pair(recp['frame'],tick);assert list(ev)==recp['events'];hist.append(list(ev))
      for z,b in enumerate(recp['decision']['batches']):
       d=recp['deliveries'][z];rawrow=row['branch_rows'][z];rb=recp['readback'][z];assert (d is None)==(rawrow is None)
       if b is not None:pred+=1;false+=int(not ev[z])
       if d is None:assert rb is None;continue
       assert rawrow['tick']==[tick,tick] and np.array_equal(unpack(rawrow['raw_input']),unpack(d['base']))
       base=unpack(d['base']).ravel();y=unpack(rawrow['actual_input']).ravel();real=unpack(d['realized']).ravel()
       actual_deltas=[exact(yy)-exact(xx) for xx,yy in zip(base,y,strict=True)];real_spent+=sum(actual_deltas,F(0))
       if rep=='fp32':
        u=unpack(d['configured']).ravel();assert np.array_equal(u,real) and np.array_equal((base+u)-base,real) and np.array_equal(base+u,y)
       else:
        assert np.array_equal(unpack(d['actual_input']).ravel(),y) and all(exact(j)==k for j,k in zip(real,actual_deltas,strict=True)) and F(*d['mass'])==sum(actual_deltas,F(0))
        if d['status']=='exact_common':
         assert b is not None;new_calls+=1;err=abs(F(*d['mass'])-F(*plan.batches[z][b].mass));nominal_error=max(nominal_error,err);assert err<=real_route.TOL
        else:assert not np.any(real)
       if not np.any(real>0):assert rb is None;continue
       try:actual=branch_increment(ts[z],rawrow)[list(cs[z].actual_branches)]
       except ValueError:assert rb is None;continue
       assert rb is not None;err=float(np.max(abs(actual-np.asarray(rb))));assert err<=1e-14;delta=max(delta,err);reads+=1;rcount+=1
       if recp['qualified'][z]:
        assert b is not None and ev[z]
        for j,k in zip(plan.batches[z][b].positions,plan.batches[z][b].branches,strict=True):assert not seen[z,j];seen[z,j]=True;v[z,j]=actual[k]/plan.scale
      if rep=='real':
       d=real_route.propose(plan,state,pol,[pre_features(row['pre'],z) for z in range(2)],tick=state.next_tick,mode=mode);assert same(d,recp['decision']);ds=[None if rr is None else real_route.deliver(plan,d,z,unpack(rr['base'])) for z,rr in enumerate(recp['deliveries'])];assert same(ds,recp['deliveries']);state,rp=real_route.transition(plan,state,d,ds,recp['frame'],recp['readback']);assert same(rp,recp);real_records.append(rp)
     if rep=='fp32':replay=audit(plan,pol,start,mode,r['records'],pre_adapter=pre_features,adjust=allocate)
     else:replay=dict(status=state.status,route_ticks=state.index,cursor=state.cursor,spent=state.spent,chain=state.chain,next_tick=state.next_tick,rows=real_records);assert real_spent==F(*state.spent)
     replays[mode]=replay;assert replay['status']==r['status'] and replay['route_ticks']==r['route_ticks'] and list(replay['cursor'])==r['cursor'] and list(replay['spent'])==r['spent'] and replay['chain']==r['chain']
     tail=r['tail'];assert len(tail)==r['tail_ticks']<=7 and len(tail)+r['route_ticks']==r['physical_ticks']<=64 and [f['tick'] for f in tail]==list(range(replay['next_tick'],replay['next_tick']+len(tail))) and r['final_clocks']==[start+r['physical_ticks']]*2
     for f in tail:event_pair(f,f['tick'])
     total+=r['physical_ticks'];e=float(np.max(abs(v-drive)));complete=bool(replay['status']=='support_complete' and np.array_equal(seen,drive>0) and e<=1e-4);f=r['field'];assert f['observed_positive']==int(seen.sum()) and f['required_positive']==int((drive>0).sum())
     evidence=sha256(json.dumps(r['records'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest();obs=tuple(np.flatnonzero(seen.ravel()).tolist());rrr=reconstruct(sp,q,m,pin,obs,v.ravel()[list(obs)],physical_source_sha=evidence);ok=complete and rrr.status=='qualified_constraint_assisted';er=rrr.max_error;val=np.frombuffer(rrr.values,dtype='<f8').reshape(2,128) if ok else None;assert f['physical_source_sha']==evidence and f['max_error']==er and f['status']==('qualified_constraint_assisted' if ok else 'refused') and list(rrr.observed_positions)==f['observed_positions'] and list(rrr.derived_positions)==f['derived_positions']
     assert (val is None and f['values'] is None) or (val is not None and np.array_equal(val,np.asarray(f['values'])))
     ro['arms'][mode]=dict(qualified=ok,status=replay['status'],field_error=er,drive_error=e,readbacks=rcount,predicted=pred,false_predicted=false,physical_ticks=r['physical_ticks'],route_ticks=r['route_ticks'],dose=float(unpair(r['spent'])),exact_real_dose=[real_spent.numerator,real_spent.denominator],max_nominal_error=float(nominal_error),new_exact_calls=new_calls,observed=int(seen.sum()),chain=r['chain'])
    strict=compare_strict(replays['correct'],replays['sham']) if rep=='fp32' else real_route.compare_strict(replays['correct']['rows'],replays['sham']['rows']);strict['physical_window_match']=rr['arms']['correct']['physical_ticks']==rr['arms']['sham']['physical_ticks'];assert same(strict,rr['strict']);ro['strict']=strict;record['representations'][rep]=ro
   out.append(record)
  assert total+8+teaching==doc['physical_ticks']
  return dict(seed=seed,archive_sha=sha256(raw).hexdigest(),physical_ticks=doc['physical_ticks'],independent_teaching_ticks=teaching,raw_actual_inverses=reads,max_inverse_delta=delta,attempts=out)
 finally:core.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--policy',type=Path,required=True);a=p.parse_args()
 for seed in SEEDS:
  r=run(a.directory/f'{seed}.json',a.assets,a.policy);(a.directory/f'audit-{seed}.json').write_text(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n');print(seed,r['physical_ticks'],r['independent_teaching_ticks'],r['raw_actual_inverses'],r['max_inverse_delta'],flush=True)
if __name__=='__main__':main()
