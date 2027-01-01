"""Independent physical receipt/field/route audit of 3-clock actual native panel."""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket

def unpack(x):
 b=bytes.fromhex(x['data']);assert sha256(b).hexdigest()==x['sha'];return np.frombuffer(b,dtype=x['dtype']).reshape(x['shape'])

def audit(doc):
 out=dict(seed=doc['seed'],training_ticks=sum(r['physical_ticks'] for r in doc['training']),arms={},pairs=[],same_seam_dose=[]);table={}
 w=world(doc['seed']+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=doc['seed'])
 for rec in doc['read']['B']:
  q=QualifiedPacket.issue(m,tuple(rec['source_address']));packet=q.validate(m);src=q.address[5];arm=rec['arm'];assert q.packet.h_sha==rec['h_sha'] and q.packet.source_pin==rec['source_pin'] and q.generation==rec['memory_generation']
  assert (src,arm) not in table;table[src,arm]=rec
  assert rec['rollback_exact'] and rec['physical_ticks']==len(rec['rows'])==3 and rec['generation']['observed_rollout_receipts_verified'] and rec['generation']['registered_vocab_count']==50257
  assert rec['end']==[rec['start'][0]+3,rec['start'][1]+3];assert rec['rows'][1]['input']['sha']==rec['rows'][2]['input']['sha']
  branch=post=spikes=events=0;plateaus=0
  for i,r in enumerate(rec['rows']):
   assert r['slot']==i and r['extra_motor_tick']==(i==2);assert r['clocks'][0]==[rec['start'][0]+i,rec['start'][1]+i] and r['clocks'][1]==[rec['start'][0]+i+1,rec['start'][1]+i+1]
   assert set(map(str,r['active']))==set(r['trees'])==set(r['columns'])==set(r['pyramidal'])
   b=p=0.
   for z,t in r['trees'].items():
    drive=unpack(t['drive']);raw=unpack(t['raw']);presented=unpack(t['presented']);before=unpack(t['before']);after=unpack(t['after']);assert abs(float(drive.sum())-t['drive_mass'])<1e-7
    np.testing.assert_allclose(presented,raw+drive,rtol=0,atol=0)
    if i and z in rec['rows'][i-1]['trees']:np.testing.assert_array_equal(before,unpack(rec['rows'][i-1]['trees'][z]['after']))
    unpack(t['tree_conductance']);unpack(t['branch']);b+=t['drive_mass'];plateaus+=t['plateau']
   for z,c in r['columns'].items():d=unpack(c['drive']);assert abs(float(d.sum())-c['drive_mass'])<1e-7;p+=c['drive_mass']
   assert abs(b-r['branch_afferent_mass'])<1e-8 and abs(p-r['post_ampa_mass'])<1e-8;branch+=b;post+=p
   ps=np.stack([unpack(r['pyramidal'][str(z)]['spikes']).reshape(-1) if str(z) in r['pyramidal'] else np.zeros(128) for z in range(2)]).reshape(-1)
   np.testing.assert_array_equal(ps,unpack(r['spikes']).reshape(-1));spikes+=int(ps.sum());M=unpack(r['mesh']);S=unpack(r['mesh_source']);assert int((S>=0).sum())==r['current_events'];events+=r['current_events']
  errors=[]
  for z in rec['forensic']:
   if z['status']=='forensic_only':
    error=float(np.max(abs(np.asarray(z['recovered'])-packet.h().reshape(2,128)[z['zone']])));assert abs(error-z['max_error'])<1e-13;errors.append(error)
  if arm.startswith('tree_'):assert abs(branch-rec['budget'])<2e-7 and post==0
  elif arm.startswith('post'):assert abs(post-rec['budget'])<2e-7 and branch==0
  else:assert branch==post==0
  v=out['arms'].setdefault(arm,dict(attempts=0,native_ticks=0,correct=0,immediate_eos=0,spikes=0,events=0,plateau_steps=0,max_forensic_error=0.,branch_mass=[],post_mass=[]));v['attempts']+=1;v['native_ticks']+=rec['generation_physical_ticks'];v['correct']+=int(rec['generation']['rows'][0]['completed_correct']);v['immediate_eos']+=int(rec['generation']['rows'][0]['immediate_eos']);v['spikes']+=spikes;v['events']+=events;v['plateau_steps']+=plateaus;v['max_forensic_error']=max(v['max_forensic_error'],max(errors,default=0.));v['branch_mass'].append(branch);v['post_mass'].append(post)
 names=sorted({s for s,_ in table});assert len(names)==2
 for arm in out['arms']:
  a,b=[table[s,arm] for s in names];assert a['baseline_sha']==b['baseline_sha'] and a['rng_sha']==b['rng_sha']
  pair=dict(arm=arm,source_pair=names,cleanup_equal=[x['result']['sha'] for x in a['cleanup']]==[x['result']['sha'] for x in b['cleanup']],h_distinct=a['h_sha']!=b['h_sha'],ticks=[])
  for p,q in zip(a['rows'],b['rows']):
   P=unpack(p['mesh']);Q=unpack(q['mesh']);S=unpack(p['mesh_source']);T=unpack(q['mesh_source']);mask=(S>=0)&(T>=0);pair['ticks'].append(dict(spike_equal=p['spikes']['sha']==q['spikes']['sha'],mesh_equal=p['mesh']['sha']==q['mesh']['sha'],source_event_indices_equal=np.array_equal(S,T),max_mesh_delta=float(np.max(abs(P-Q))),max_current_mesh_delta=float(np.max(abs(P[mask]-Q[mask]))) if mask.any() else None,distinct_branch_zones=sum(p['trees'][z]['after']['sha']!=q['trees'][z]['after']['sha'] for z in set(p['trees'])&set(q['trees']))))
  out['pairs'].append(pair)
 for s in names:
  for A,B,key in [('tree_temporal','tree_sham','branch_afferent_mass'),('tree_temporal','tree_collapsed','branch_afferent_mass'),('post3','post_sham3','post_ampa_mass')]:
   a,b=table[s,A],table[s,B];assert a['baseline_sha']==b['baseline_sha'] and a['rng_sha']==b['rng_sha'];x=sum(r[key] for r in a['rows']);y=sum(r[key] for r in b['rows']);assert abs(x-y)<2e-7;out['same_seam_dose'].append(dict(source=s,arms=[A,B],mass=[x,y],same_cumulative_dose=True))
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(audit(json.loads(a.input.read_text())),indent=2,allow_nan=False)+'\n')
