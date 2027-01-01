"""Independent raw current preview vs committed parity audit.
Snapshot/rollback owner hashes verified by native runner and preserved; no
need to rerun or simulate additional physical ticks here.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import event_pair,unpack,digest
from experiments.knowledge_core_unification.yellow.y501.tonic import verify,unpack as tonic_unpack,BASE
SEEDS=(28211,28213,28217)
def run(path):
 raw=path.read_bytes();d=json.loads(raw);seed=d['seed'];assert seed in SEEDS and d['status']=='complete' and len(d['rows'])==8
 assert d['committed_ticks']==16+(20 if d['trained'] else 0) and d['preview_ticks']==8
 rows=[];local=stock=reach=0
 for i,r in enumerate(d['rows']):
  assert r['index']==i and r['pre_sha']==r['restored_sha'] and r['rng']==r['restored_rng'] and r['start']==r['restored_clock'] and r['committed_clock']==[r['start'][0]+1,r['start'][1]+1] and r['match']
  a=r['preview'];b=r['actual'];assert digest(a)==digest(b);tick=r['committed_clock'][0];assert list(event_pair(a['frame'],tick))==a['stock_event']
  for z,l in enumerate(a['local']):
   if l is None:continue
   assert l['tick']==[tick,tick] and l['chem']['tick']==tick and np.all(unpack(l['stock_tonic'])==BASE)
   p=l['plan'];assert p is not None and verify(p) and p['zone']==z and p['tick']==tick and p['chem']==l['chem']
   ag=unpack(l['actual_v']).reshape(-1).astype('f4')-unpack(l['actual_theta']).reshape(-1).astype('f4');s=unpack(l['actual_s']).reshape(-1)>0
   assert l['valid'] and np.array_equal(ag,tonic_unpack(p['gap'])) and np.array_equal(s,tonic_unpack(p['stock_spike']))
   assert l['reachable']==bool(p['status']=='active_planned' and p['extra_units']>0)
   local+=1;reach+=int(l['reachable'])
  stock+=sum(a['stock_event']);rows.append(dict(tick=tick,pre_sha=r['pre_sha'],rng=r['rng'],snapshot_sha=r['snapshot_sha'],frame_sha=digest(a['frame']),local_sha=digest(a['local']),actual_stock=a['stock_event'],hypothetical_reach=[x['reachable'] if x else None for x in a['local']],snapshot_s=r['snapshot_s'],preview_s=r['preview_s'],restore_s=r['restore_s'],actual_s=r['actual_s']))
 return dict(seed=seed,archive_sha=sha256(raw).hexdigest(),committed_ticks=d['committed_ticks'],preview_ticks=d['preview_ticks'],exact_owner_rollbacks=len(rows),exact_current_observations=len(rows),local_comparator_rows=local,stock_events=stock,hypothetical_reachable=reach,rows=rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[run(a.directory/f'{seed}.json') for seed in SEEDS];a.out.write_text(json.dumps(rows,separators=(',',':'),allow_nan=False)+'\n');print([(r['seed'],r['committed_ticks'],r['preview_ticks'],r['local_comparator_rows'],r['stock_events'],r['hypothetical_reachable']) for r in rows])
