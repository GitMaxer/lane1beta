"""Independent actual directed connector arithmetic and current g audit.
Raw actual trained connector witnesses stay local. No claim inferred from
coactivation; actual previous event and each ordered sum verified."""
import json,sys,hashlib
from pathlib import Path
from fractions import Fraction as F
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
from experiments.knowledge_core_unification.yellow.y569.run import causal,choose_edge
from experiments.knowledge_core_unification.yellow.y557.plan import events
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
def connector(c,r):
 x=torch.from_numpy(unpack(r['input']).copy());idx=torch.from_numpy(unpack(c['indices']).copy());w=torch.from_numpy(unpack(c['weights']).copy());b=c['block'];pre=c['n_pre'];post=c['n_post'];nr=post//b;nk=idx.shape[1]
 assert x.shape==(1,pre) and w.shape==(nr,nk,b,b) and idx.dtype==torch.long and bool(torch.isfinite(w).all())
 if nk/(pre//b)>c['crossover']:
  W=torch.zeros(post,pre,dtype=x.dtype)
  rr=(torch.arange(nr)[:,None,None,None]*b+torch.arange(b)[None,None,None,:]).expand_as(w)
  cc=(idx[:,:,None,None]*b+torch.arange(b)[None,None,:,None]).expand_as(w)
  W.index_put_((rr.reshape(-1),cc.reshape(-1)),w.reshape(-1),accumulate=True);y=x@W.t();assert r['mode']=='DENSE_GEMM_FALLBACK'
 else:
  y=torch.einsum('brki,rkio->bro',x.reshape(1,pre//b,b)[:,idx,:],w).reshape(1,post);assert r['mode']=='BLOCK_SPARSE_32x32'
 assert np.array_equal(y.numpy(),unpack(r['raw'])) and data_sha256(w)==r['weight_sha']
def normalize(a):
 return {**a,'previous':{int(k):v for k,v in a['previous'].items()},'columns':{int(k):v for k,v in a['columns'].items()}}
def review(v,prev,cc):
 a=normalize(v);f=a['frame'];events(f,f['tick'],4,2);sp=unpack(prev['spikes']);assert unpack(f['mesh']).shape==(1,128) and np.isfinite(unpack(f['mesh'])).all()
 assert f['tick']==prev['tick']+1
 for z,k in a['previous'].items():assert np.array_equal(unpack(k),sp[z] if z in prev['active'] else np.zeros_like(sp[z]))
 assert set(a['columns'])==set(f['active']);edges=set()
 for r in a['edges']:
  e=tuple(r['edge']);assert e in cc and e not in edges and r['tick']==[f['tick']]*2 and np.array_equal(unpack(r['input']),unpack(a['previous'][e[0]]));edges.add(e);connector(cc[e],r)
  assert r['gain'] in (.5,1.) and np.array_equal(unpack(r['delivered']),unpack(r['raw'])*r['gain'])
 for z,c in a['columns'].items():
  er=[r for r in a['edges'] if r['edge'][1]==z];assert [r['edge'] for r in er]==c['edges']
  assert {tuple(r['edge']) for r in er}=={(i,z) for i in ((z-1)%4,(z-2)%4)}
  x=np.zeros_like(unpack(c['x_fb']))
  for r in er:x=x+unpack(r['delivered'])
  if a['broadcast'] is not None:x=x+unpack(a['broadcast'])[None,:]
  assert np.array_equal(x,unpack(c['x_fb'])) and np.array_equal(unpack(c['spikes']),unpack(f['spikes'])[z])
 return a
def audit(path):
 b=path.read_bytes();doc=json.loads(b);assert doc['seed'] in (28381,28383,28387) and doc['status']=='complete' and len(doc['warmup'])==8 and len(doc['groups'])==8
 seed=doc['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',sorted(w.states)[0],'patient'));assert q.packet.h_sha==doc['h_sha'] and q.packet.source_pin==doc['source_pin']
 cc={tuple(c['edge']):c for c in doc['connectors']};assert doc['connector_weight']==data_sha256({k:(torch.from_numpy(unpack(v['indices']).copy()),torch.from_numpy(unpack(v['weights']).copy())) for k,v in cc.items()});assert set(cc)=={(z,(z+k)%4) for z in range(4) for k in (1,2)}
 prev=doc['warmup'][-1];out=dict(seed=doc['seed'],raw_sha=hashlib.sha256(b).hexdigest(),h_sha=doc['h_sha'],committed=doc['physical_ticks'],speculative=doc['speculative_ticks'],groups=[],trajectory=[]);spec=0
 assert doc['stock']['physical_ticks']==8 and doc['stock']['start']==doc['rest_clock'] and doc['stock']['frames'][0]['tick']==prev['tick']+1
 for i,r in enumerate(doc['groups']):
  a=review(r['stock'],prev,cc);b=review(r['candidate'],prev,cc);c=review(r['actual'],prev,cc);assert digest(b)==digest(c) and r['selected_exact'] and r['clock']==[prev['tick']]*2
  if i==0:assert digest(a['frame'])==digest(doc['stock']['frames'][0])
  e=choose_edge(a);assert digest(causal(a,b,e))==digest(r['difference']);spec+=1+int(e is not None);out['groups'].append(r['difference']);prev=c['frame']
  base=doc['stock']['frames'][i];assert base['tick']==prev['tick'] and a['weights']==b['weights']==c['weights']==doc['connector_weight']
  out['trajectory'].append(dict(tick_offset=i+1,own_spike_difference=int(np.sum(unpack(base['spikes'])!=unpack(prev['spikes']))),mesh_winner_difference=int(np.sum(unpack(base['source'])!=unpack(prev['source']))),mesh_activity_difference=float(np.linalg.norm(unpack(base['mesh'])-unpack(prev['mesh']))),zone_chemistry_difference=float(np.max(abs(unpack(base['zone_state'])-unpack(prev['zone_state']))))))
 assert spec==doc['speculative_ticks'] and doc['physical_ticks']==doc['training_ticks']+8+8+8
 return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
