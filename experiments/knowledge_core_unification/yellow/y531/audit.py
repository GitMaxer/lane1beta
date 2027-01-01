"""Independently verify raw active-preview and stock current local outputs,
both exact native root and full-owner rollback pins. Root hash is narrower
than full and is not an implicit authorization to remove the latter.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import event_pair,unpack
from experiments.knowledge_core_unification.yellow.y501.tonic import verify,after_local,unpack as tonic_unpack,BASE
def run(path):
 raw=path.read_bytes();d=json.loads(raw);assert d['status']=='complete' and d['seed']==28247 and d['committed_ticks']==36 and d['preview_ticks']==8 and len(d['rows'])==8
 out=[];nonzero=units=active_events=stock_events=0
 for r in d['rows']:
  assert r['pre_sha']==r['restored_sha'] and r['snapshot_sha']==r['restored_snapshot_sha'] and r['rng']==r['restored_rng'] and r['start']==r['restored_clock'] and r['committed_clock']==[r['start'][0]+1,r['start'][1]+1]
  tick=r['committed_clock'][0];a=r['preview'];b=r['actual'];pe=list(event_pair(a['frame'],tick));se=list(event_pair(b['frame'],tick));assert pe==a['stock_event'] and se==b['stock_event'];active_events+=sum(pe);stock_events+=sum(se);local=[]
  for z,(u,v) in enumerate(zip(a['local'],b['local'],strict=True)):
   for l in (u,v):
    assert l is not None and l['tick']==[tick,tick] and l['chem']['tick']==tick and np.all(unpack(l['stock_tonic'])==BASE)
    p=l['plan'];assert p is not None and verify(p) and p['zone']==z and p['tick']==tick and p['chem']==l['chem']
   gu=unpack(u['actual_v']).reshape(-1).astype('f4')-unpack(u['actual_theta']).reshape(-1).astype('f4');su=unpack(u['actual_s']).reshape(-1)>0;tu=unpack(u['applied']).reshape(-1).astype('f4');rr=after_local(u['plan'],tu,su,gu);assert rr['sha']==u['active_verified']['sha'] and rr['mask_exact'] and rr['safe_actual_dose'];nonzero+=int(rr['actual_extra_units']>0);units+=rr['actual_extra_units']
   gv=unpack(v['actual_v']).reshape(-1).astype('f4')-unpack(v['actual_theta']).reshape(-1).astype('f4');sv=unpack(v['actual_s']).reshape(-1)>0;assert np.array_equal(gv,tonic_unpack(v['plan']['gap'])) and np.array_equal(sv,tonic_unpack(v['plan']['stock_spike'])) and np.all(unpack(v['applied'])==BASE)
   local.append(dict(zone=z,preview_tonic_units=rr['actual_extra_units'],preview_actual_spikes=rr['actual_count'],preview_event=pe[z],stock_event=se[z]))
  out.append({k:r[k] for k in ('index','pre_sha','snapshot_sha','restored_sha','restored_snapshot_sha','root_before_s','root_after_s','owner_before_s','owner_after_s')}|{'local':local})
 means={k:float(np.mean([r[k] for r in out])) for k in ('root_before_s','root_after_s','owner_before_s','owner_after_s')}
 return dict(seed=d['seed'],raw_sha=sha256(raw).hexdigest(),committed_ticks=d['committed_ticks'],preview_ticks=d['preview_ticks'],full_exact_restore=len(out),root_exact_restore=len(out),nonzero_actual_preview_local=nonzero,preview_tonic_units=units,preview_actual_events=active_events,stock_actual_events=stock_events,timing_mean=means,rows=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.archive);a.out.write_text(json.dumps(d,separators=(',',':'),allow_nan=False)+'\n');print({k:v for k,v in d.items() if k!='rows'})
