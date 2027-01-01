"""Independent reconstruction of actual fresh owner's sparse physical map.
No native ticks or learning in this replay.
"""
import argparse,json,random,math
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y427.authority import QualifiedPacket
from ..y436.minimax_schedule import PacketPin
from ..y438.dose import quantize
from ..y451.event import opportunities
from ..y437.audit import unpack
from .sparse_codec import pair,valid,make_plan,schedule,admit
from .run import mass,N,SEEDS
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

def audit(p,assets):
 raw=p.read_bytes();x=json.loads(raw);seed=x['seed'];torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  assert x['status']=='complete';trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)];cs=pair(trees,pos);assert [json.loads(json.dumps(asdict(c))) for c in cs]==x['codecs'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);op=opportunities(x['anchor']['frames'],cs[0].physical_k);limited=np.zeros_like(op);need=math.ceil(16/cs[0].k)
  for z in range(2):slots=np.flatnonzero(op[:,z].any(1));limited[slots[:need],z]=op[slots[:need],z]
  mp=make_plan(cs,trees,limited);assert mp.map_sha==x['map']['map_sha'];ticks=x['anchor']['physical_ticks'];assert ticks==N;attempts=[]
  for a in x['attempts']:
   i=a['source'];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient'));pin=PacketPin.capture(q,m);ds,s=schedule(mp,trees,q,m,pin,.9);ds=[quantize(v.astype('f4'))[0] for v in ds];sham=[v.copy() for v in ds]
   for z,c in enumerate(cs):
    for t in range(N):
     es=[c.electrodes[b] for p,tt,b in mp.temporal.assignments[z] if tt==t];sham[z][t,es]=ds[z][t,es[::-1]]
   assert all(mass(a)==mass(b) for d,e in zip(ds,sham) for a,b in zip(d,e));info={'source':i,'arms':[],'matched':True}
   for ar,d in zip(a['arms'],(ds,sham),strict=True):
    run=ar['run'];ticks+=run['physical_ticks'];assert run['physical_ticks']==len(run['frames']);r={'mode':ar['mode'],'status':run['status'],'ticks':run['physical_ticks']}
    if run['status']=='complete':
     assert run['scale']==s;assert all(mass(unpack(row['realized']))==mass(v) for z,vs in zip(run['rows'],d) for row,v in zip(z,vs));v=admit(mp,trees,q,m,pin,run);rr=asdict(v);rr['values']=None if v.values is None else v.values.hex();assert json.loads(json.dumps(rr))==ar['receipt'];r.update(receipt=v.status,error=v.max_error,observed_slots=v.observed_slots,assigned_slots=v.assigned_slots)
    else:info['matched']=False;r['refusal']=run['partial'];assert run['status']=='dose_refused'
    info['arms'].append(r)
   attempts.append(info)
  assert ticks==x['physical_ticks'];return dict(seed=seed,raw_sha=sha256(raw).hexdigest(),ticks=ticks,full_map=x['stock_full_map'],k=cs[0].k,actual_branches=[c.actual_branches for c in cs],selected=x['map']['selected_event_slots'],attempts=attempts)
 finally:core.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[audit(a.directory/f'{s}.json',a.assets) for s in SEEDS];a.out.write_text(json.dumps(rows,allow_nan=False,separators=(',',':'))+'\n');print(sum(x['ticks'] for x in rows),rows)
if __name__=='__main__':main()
