"""Recompute history-only pre-held hypotheses then evaluate actual unique
neutral opportunity. No factual readout and no counterfactual authority."""
import json,sys,hashlib
from pathlib import Path
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y565.learn import select as iid,replay_opportunity
from experiments.knowledge_core_unification.yellow.y566.cover import select,history
def audit(path):
 b=path.read_bytes();doc=json.loads(b);assert doc['status']=='complete' and doc['seed'] in (28371,28373,28377)
 assert len(doc['warmup'])==8 and doc['physical_ticks']==doc['training_ticks']+8+32
 seed=doc['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed)
 h,masks=history(doc['baseline'],doc['warmup']);assert h.seal==doc['history_sha'] and h.next_tick==doc['clock'][0]+1
 caps=tuple(doc['capacities']);safe=safety(doc['chemistry']);plans=[]
 for a,name in zip(doc['plans'],sorted(w.states)[:2],strict=True):
  q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));before=q.packet.payload
  try:p=dict(source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,variants={k:iid(q.packet.h()>0,caps,safe,h,k) for k in ('fast','slow','mix')},robust=select(q.packet.h()>0,caps,safe,doc['baseline'],doc['warmup']),status='mapped')
  except ValueError as ex:p=dict(source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,status='refused',reason=str(ex))
  assert digest(p)==digest(a) and q.validate(m).payload==before;plans.append(p)
 assert doc['seal']==digest([doc['baseline'],doc['rng'],doc['clock'],doc['chemistry'],h.seal,plans])
 held=doc['held'];assert held['scope']=='actual_neutral_stock_no_branch_control' and held['physical_ticks']==32 and held['start']==doc['clock']
 frames=held['frames'];assert len(frames)==32 and [f['tick'] for f in frames]==list(range(h.next_tick,h.next_tick+32))
 out=dict(seed=seed,raw_sha=hashlib.sha256(b).hexdigest(),seal=doc['seal'],training_ticks=doc['training_ticks'],warmup_ticks=8,held_ticks=32,physical_ticks=doc['physical_ticks'],sources=[]);hor=(1,2,4,8,16,32)
 for p in plans:
  o=dict(source=p['source'],h_sha=p['h_sha'],status=p['status']);out['sources'].append(o)
  if p['status']!='mapped':continue
  z=p['robust'];base=z.get('baseline_demand',p['variants']['mix'].get('baseline_demand'));o['variants']={}
  if base is not None:o['variants']['baseline']=[replay_opportunity(base,frames[:n]) for n in hor]
  for k,v in (*p['variants'].items(),('robust',z)):
   if v['status']!='detached_hypothesis':o['variants'][k]=dict(status=v['status']);continue
   o['variants'][k]=[replay_opportunity(v['demand'],frames[:n]) for n in hor]
  o['robust_changed']=z.get('changed',False)
 return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
