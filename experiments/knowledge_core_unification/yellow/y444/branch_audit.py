"""Independent actual-row audit: reconstruct from branch voltage, not supplied drive."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from itertools import combinations
import numpy as np
import torch
from .signed import SignedBranchCodec as BranchCodec
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

def unpack(v):
 b=bytes.fromhex(v['data']);assert sha256(b).hexdigest()==v['sha'];return np.frombuffer(b,dtype=v['dtype']).reshape(v['shape'])
def signature(frames,key):
 return b''.join(unpack(r[key]).tobytes() for r in frames)
def pair_differences(signals):
 return [int(np.count_nonzero(a!=b)) for a,b in combinations(signals,2)]
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();out=[];torch.set_num_threads(1)
 for file in a.inputs:
  x=json.loads(file.read_text());seed=x['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
  core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
  try:
   assert x['rollback_exact'];trees=[c.dendrite for c in core.moe_cortex.columns];codecs=[BranchCodec.fit(t,tuple(d['positions'])) for t,d in zip(trees,x['codecs'])]
   assert all(c.map_sha==d['map_sha'] for c,d in zip(codecs,x['codecs']));result={};groups={}
   for r in x['runs']:
    assert r['physical_ticks']==len(r['frames'])==8 and r['complete'];field=np.array(r['field']).reshape(2,128);recs=[];mass=0.;actual_mass=0.;volt=[];branches=[];plateaus=0
    for z,(rows,c,t) in enumerate(zip(r['rows'],codecs,trees)):
     assert len(rows)==8;first=rows[:c.ticks];rest=rows[c.ticks:];assert all(not unpack(k['delivered']).any() for k in rest)
     dts={k['dt'] for k in first};assert len(dts)==1
     recs.append(c.recover(t,[unpack(k['prior_v'])[0] for k in first],[unpack(k['branch_v'])[0] for k in first],[unpack(k['raw_input'])[0] for k in first],dts.pop(),r['scale']))
     for k in rows:
      mass+=float(np.abs(unpack(k['delivered']).astype('f8')).sum());actual_mass+=float(np.abs(unpack(k['realized']).astype('f8')).sum());volt.append(unpack(k['branch_v']).tobytes());branches.append(unpack(k['integrated']).tobytes());plateaus+=k['plateau']
    assert abs(mass-r['configured_l1'])<1e-12
    sp=np.concatenate([unpack(f['spikes']).ravel() for f in r['frames']]);me=np.concatenate([unpack(f['mesh']).ravel() for f in r['frames']]);ev=sum(int((unpack(f['source'])>=0).sum()) for f in r['frames']);rec=np.stack(recs)
    rr=dict(source=r['source'],mode=r['mode'],max_error=float(np.max(abs(rec-field))),rmse=float(np.sqrt(np.mean((rec-field)**2))),mass=mass,actual_mass=actual_mass,spikes=int(sp.sum()),mesh_current_events=ev,plateaus=plateaus,sp=sp,me=me,volt=b''.join(volt),branch=b''.join(branches),cleanup=sha256(json.dumps(r['cleanup'],sort_keys=True).encode()).hexdigest(),chem=r['frames'][-1]['chem'])
    groups.setdefault(r['mode'],[]).append(rr)
   for mode,rs in groups.items():
    assert len(rs)==4;sp=[r['sp'] for r in rs];me=[r['me'] for r in rs];result[mode]=dict(sources=len(rs),max_error=max(r['max_error'] for r in rs),mean_rmse=float(np.mean([r['rmse'] for r in rs])),mass_range=[min(r['mass'] for r in rs),max(r['mass'] for r in rs)],realized_range=[min(r['actual_mass'] for r in rs),max(r['actual_mass'] for r in rs)],spikes=sum(r['spikes'] for r in rs),mesh_events=sum(r['mesh_current_events'] for r in rs),plateaus=sum(r['plateaus'] for r in rs),distinct_spikes=len({v.tobytes() for v in sp}),distinct_mesh=len({v.tobytes() for v in me}),spike_pair_differences=pair_differences(sp),mesh_pair_differences=pair_differences(me),distinct_branch=len({r['branch'] for r in rs}),distinct_voltage=len({r['volt'] for r in rs}),distinct_cleanup=len({r['cleanup'] for r in rs}),last_chemistry=[r['chem'] for r in rs]);
   assert len({r['cleanup'] for rs in groups.values() for r in rs})==1
   print(seed,{m:{k:v for k,v in rs.items() if k!='last_chemistry'} for m,rs in result.items()},flush=True);out.append(dict(seed=seed,physical_ticks=sum(r['physical_ticks'] for r in x['runs']),raw_sha=sha256(file.read_bytes()).hexdigest(),all_cleanupexact=True,result=result))
  finally:core.close()
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
