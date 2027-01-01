"""Independent check of stored physical refractory observations."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.yellow.y536.refractory import predict
def unpack(x):
 b=bytes.fromhex(x['data']);assert hashlib.sha256(b).hexdigest()==x['sha'];return np.frombuffer(b,dtype=x['dtype']).reshape(x['shape'])
def audit(p):
 b=p.read_bytes();d=json.loads(b);assert d['status']=='complete'
 n=active=blocked=active_blocked=events=0
 for i,r in enumerate(d['rows']):
  assert r['index']==i and r['end']==[x+1 for x in r['start']]
  for z,x in enumerate(r['pre']):
   c=x['certificate'];a,pred=predict(unpack(x['raw']),clock=r['start'][0],next_tick=r['end'][0],last_active=c['last_active'],dt=c['dt'],zone=z)
   assert pred==c and np.array_equal(a,unpack(x['predicted']))
   impossible=c['status']=='impossible_own_spike';n+=1;blocked+=impossible
   if str(z) in r['local']:
    loc=r['local'][str(z)];active+=1;active_blocked+=impossible
    assert np.array_equal(unpack(loc['current']),a)
    if impossible:assert not np.any(unpack(loc['actual_spikes'])>0) and not r['events'][z]
   events+=r['events'][z]
 return dict(seed=d['seed'],physical_ticks=d['physical_ticks'],direct_ticks=len(d['rows']),certificates=n,active_comparisons=active,all_blocked=blocked,active_blocked=active_blocked,events=events,raw_sha256=hashlib.sha256(b).hexdigest())
if __name__=='__main__':
 p=Path(sys.argv[1]);s=[audit(p/f'{i}.json') for i in (28255,28259,28261)];print(json.dumps(s,indent=2))
