"""Independent signed feedback impulse and actual compartment readout."""
import json,sys,hashlib
from pathlib import Path
from fractions import Fraction as F
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
from experiments.knowledge_core_unification.yellow.y570.run import causal,choose_edge,differences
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
  assert r['gain'] in (0.,.5,1.) and np.array_equal(unpack(r['delivered']),unpack(r['raw'])*r['gain'])
 for z,c in a['columns'].items():
  er=[r for r in a['edges'] if r['edge'][1]==z];assert [r['edge'] for r in er]==c['edges']
  assert {tuple(r['edge']) for r in er}=={(i,z) for i in ((z-1)%4,(z-2)%4)}
  x=np.zeros_like(unpack(c['x_fb']))
  for r in er:x=x+unpack(r['delivered'])
  if a['broadcast'] is not None:x=x+unpack(a['broadcast'])[None,:]
  assert np.array_equal(x,unpack(c['x_fb'])) and np.array_equal(unpack(c['spikes']),unpack(f['spikes'])[z])
 for state in a['state']:
  assert set(state)=={'v_a','v_d','v_s','ca','energy','branch_v','plateau'}
  for k,v in state.items():
   x=unpack(v);assert x.shape==((1,128,7) if k in ('branch_v','plateau') else (1,128)) and np.isfinite(x).all()
 return a
def audit(path,prior):
 data=path.read_bytes();doc=json.loads(data);old=json.loads(prior.read_bytes());assert doc['seed']==old['seed'] and doc['seed'] in (28381,28383,28387) and doc['status']==old['status']=='complete'
 seed=doc['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',sorted(w.states)[0],'patient'));assert q.packet.h_sha==doc['h_sha']==old['h_sha'] and q.packet.source_pin==doc['source_pin']==old['source_pin']
 for k in ('warmup','training_ticks','rest_clock','rest_rng','weight','connector_weight','connectors'):assert digest(doc[k])==digest(old[k])
 cc={tuple(c['edge']):c for c in doc['connectors']};assert set(cc)=={(z,(z+k)%4) for z in range(4) for k in (1,2)}
 tc=doc['training_ticks']+8;out=dict(seed=seed,raw_sha=hashlib.sha256(data).hexdigest(),prior_sha=hashlib.sha256(prior.read_bytes()).hexdigest(),h_sha=doc['h_sha'],arms={});base=None
 for label,gain in [('stock',1.),('half',.5),('full',0.)]:
  arm=doc['arms'][label]
  if label!='stock' and doc['edge'] is None:assert arm['status']=='no_nonzero_safe_edge';out['arms'][label]=dict(status=arm['status']);continue
  assert arm['status']=='complete' and len(arm['rows'])==16
  prev=doc['warmup'][-1];xs=[]
  for i,r in enumerate(arm['rows']):
   a=review(r,prev,cc);assert a['weights']==doc['connector_weight'];tc+=1;xs.append(a);prev=a['frame']
   if i==0 and label!='stock':
    assert arm['initial']==doc['arms']['stock']['initial']
    acute=causal(base[0],a,tuple(doc['edge']),gain)
   else:assert all(v['gain']==1. for v in a['edges'])
  if label=='stock':
   base=xs;chosen=choose_edge(base[0]);assert digest(chosen)==digest(doc['edge'])
   assert digest(xs[0]['frame'])==digest(old['groups'][0]['stock']['frame'])
   assert digest(xs[0]['edges'])==digest(old['groups'][0]['stock']['edges'])
   out['arms'][label]=dict(status='complete',ticks=16)
  else:
   out['arms'][label]=dict(status='complete',ticks=16,acute=acute,trajectory=[differences(a,b) for a,b in zip(base,xs,strict=True)])
 assert tc==doc['physical_ticks'];out['committed']=tc;out['speculative']=0;out['edge']=doc['edge'];return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
