"""Independent actual g allocation, branch reconstruction and matched dose audit."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from fractions import Fraction
import numpy as np
import torch
from ..y431.branch_codec import BranchCodec
from ..y433.audit import unpack
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

def qsum(a):return sum(Fraction(float(v)) for v in a.ravel())
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();out=[];torch.set_num_threads(1)
 for file in a.inputs:
  x=json.loads(file.read_text());seed=x['seed'];base=dict(seed=seed,raw_sha=sha256(file.read_bytes()).hexdigest())
  if 'preflight_refused' in x:out.append(dict(base,**x));continue
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
  try:
   trees=[c.dendrite for c in core.moe_cortex.columns];codecs=[BranchCodec.fit(t,tuple(d['positions'])) for t,d in zip(trees,x['codecs'])];assert all(c.map_sha==d['map_sha'] for c,d in zip(codecs,x['codecs']))
   physical=x['anchor']['physical_ticks'];records=[]
   for pp in x['pairs']:
    info={k:pp[k] for k in pp if k!='runs'};info['arms']=[]
    if not pp['runs']:records.append(info);continue
    mass=[];realized=[];drives=[];spikes=[];mesh=[];complete=True
    for arm in pp['runs']:
     r=arm['receipt'];physical+=r['physical_ticks'];assert r['field_sha']==pp['source_field_sha'] and r['complete'];f=np.array(r['field']).reshape(2,128);recs=[];m=[];real=[];ds=[];changes=0;ok=True
     for z,(rows,c,t) in enumerate(zip(r['rows'],codecs,trees)):
      assert len(rows)==8 and not unpack(rows[0]['delivered']).any();first=rows[1:4];dts={d['dt'] for d in first};assert len(dts)==1
      rr=c.recover(t,[unpack(k['prior_v'])[0] for k in first],[unpack(k['branch_v'])[0] for k in first],[unpack(k['raw_input'])[0] for k in first],dts.pop(),1.)
      for j,pos in enumerate(c.positions):
       scale=arm['slot_scales'][z][j//c.k];gain=arm['gain'][(z*128+pos)//32]
       if gain:rr[pos]/=scale*gain
      recs.append(rr)
      for j,k in enumerate(rows):
       conf=unpack(k['delivered']);got=unpack(k['realized']).reshape(conf.shape);ok&=np.array_equal(conf,got);m.append(str(qsum(conf)));real.append(str(qsum(got)));ds.append(conf.tobytes());changes+=int(k['adjust_status']['changed'])
       if j in (1,2,3):assert qsum(conf)==Fraction(arm['mass_units'][z][j-1],2**22)
       else:assert not conf.any()
     sp=b''.join(unpack(q['spikes']).tobytes() for q in r['frames']);me=b''.join(unpack(q['mesh']).tobytes() for q in r['frames']);events=sum(int((unpack(q['source'])>=0).sum()) for q in r['frames']);spike_count=sum(int(unpack(q['spikes']).sum()) for q in r['frames'])
     complete&=bool(arm['first_anchor_match'] and ok);mass.append(m);realized.append(real);drives.append(b''.join(ds));spikes.append(sp);mesh.append(me)
     info['arms'].append(dict(mode=arm['mode'],first_anchor_match=arm['first_anchor_match'],exact_realized=bool(ok),max_error=float(np.max(abs(np.stack(recs)-f))),spikes=spike_count,events=events,adjusted=changes,dose=m,chemistry=[dict(tick=q['tick'],atp=unpack(q['zone_state'])[:,0].tolist(),ado=unpack(q['zone_state'])[:,1].tolist()) for q in r['frames']]))
    info.update(exact_matched=bool(complete and mass[0]==mass[1]==mass[2] and realized[0]==realized[1]==realized[2]),adaptive_frozen_distinct_drive=drives[0]!=drives[1],adaptive_frozen_distinct_spikes=spikes[0]!=spikes[1],adaptive_frozen_distinct_mesh=mesh[0]!=mesh[1],adaptive_sham_distinct_spikes=spikes[0]!=spikes[2],adaptive_sham_distinct_mesh=mesh[0]!=mesh[2]);records.append(info)
   res=dict(base,physical_ticks=physical,anchor_atp=unpack(x['anchor']['frames'][0]['zone_state'])[:,0].tolist(),anchor_ado=unpack(x['anchor']['frames'][0]['zone_state'])[:,1].tolist(),planned=4,records=records);out.append(res);print(seed,physical,[(r['adaptive_status'],r['frozen_status'],r.get('exact_matched'),r.get('adaptive_frozen_distinct_drive'),r.get('adaptive_frozen_distinct_spikes')) for r in records],flush=True)
  finally:core.close()
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
