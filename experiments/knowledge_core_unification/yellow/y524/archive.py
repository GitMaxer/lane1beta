"""Partial closure diagnostic on independently audited actual existing
current branch readbacks. Does not convert original physical refusal into
current authority or invent unmeasured evidence."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from experiments.knowledge_core_unification.yellow.y459.capture import fixture
from experiments.knowledge_core_unification.yellow.y485.online import event_pair
from experiments.knowledge_core_unification.yellow.y524.partial import close
PANELS={'Y500':(28031,28033,28037),'Y507':(28061,28063,28067),'Y512':(28141,28143,28147),'Y514':(28151,28153,28157),'Y517':(28171,28173,28177)}
def run(stage,path):
 raw=path.read_bytes();doc=json.loads(raw);seed=doc['seed'];assert doc['status']=='complete'
 if stage=='Y517':_,m,sources,_,_=fixture(seed)
 else:m=Memory.acquire(world(seed+20000,12).body,('sense',),width=256,seed=seed)
 rows=[]
 for a in doc['attempts']:
  name=sources[a['source']]['id'] if stage=='Y517' else f'held-{a["source"]}'
  q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));packet=q.validate(m);pin=PacketPin.capture(q,m);assert packet.h_sha==a['field_sha'] and packet.source_pin==a['source_pin']
  for rep,r in a.get('representations',{'full':a}).items():
   for mode,arm in r['arms'].items():
    if arm.get('field') is None or mode in ('sham','tonic_sham'):continue
    if 'plan' in r:plan=r['plan']
    else:
     key='passive' if mode=='passive_stock' else 'history';plan=r['plans'][key]
    assert plan['packet_pin']==packet.source_pin
    values={};chains=[]
    for row in arm['records']:
     rc=row['receipt'];tick=rc['decision']['tick'];ev=event_pair(rc['frame'],tick);assert list(ev)==rc['events']
     for z,b in enumerate(rc['decision']['batches']):
      if b is None or not rc['qualified'][z]:continue
      assert ev[z] and rc['readback'][z] is not None;ba=plan['batches'][z][b]
      for pos,j in zip(ba['positions'],ba['branches'],strict=True):
       i=128*z+pos;assert i not in values;values[i]=float(rc['readback'][z][j])/float(plan['scale'])
      chains.append(rc['chain'])
    obs=tuple(sorted(values));v=[values[i] for i in obs];assert len(obs)==arm['field']['observed_positive']
    c=close(q,m,pin,obs,v);d=asdict(c);d.pop('values');d['observed_sha']=sha256(np.array(v,dtype='<f8').tobytes()).hexdigest();d['chains_sha']=sha256(json.dumps(chains,separators=(',',':')).encode()).hexdigest()
    d.update(source=a['source'],representation=rep,mode=mode,old_status=arm['field']['status'],old_route_status=arm['status']);rows.append(d)
 return dict(seed=seed,stage=stage,raw_sha=sha256(raw).hexdigest(),rows=rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 owners=[run(stage,a.root/f'zap-{stage.lower()}'/f'{seed}.json') for stage,seeds in PANELS.items() for seed in seeds]
 summary={}
 for k in PANELS:
  rs=[r for o in owners if o['stage']==k for r in o['rows']];ok=[r for r in rs if r['status']=='archive'];summary[k]=dict(attempts=len(rs),old_qualified=sum(r['old_status']!='refused' for r in rs),closure_pass=len(ok),old_refusal_closure=sum(r['old_status']=='refused' for r in ok),old_qualified_closure_refusal=sum(r['old_status']!='refused' and r['status']!='archive' for r in rs),max_qualified_error=max((r['max_field_error'] for r in ok),default=0))
 a.out.write_text(json.dumps(dict(scope='archive math only, current actual event branch receipts supplied by previously audited experiments',summary=summary,owners=owners),separators=(',',':'),allow_nan=False)+'\n');print(summary)
