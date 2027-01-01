"""Source-free fast/slow history on actual Y558 neutral warmup.
Future no-drive physical frames are used only for evaluation of opportunity,
not for selecting the geometry, nor as proof of delivered factual values."""
import sys,json,hashlib
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y558.audit import audit
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y565.learn import *
def review(path):
 a=audit(path);doc=json.loads(path.read_bytes());seed=doc['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed)
 warm=doc['warmup'];h=begin(doc['rest_sha'],warm[0]['tick'])
 for f in warm:h=observe(h,h.owner,f,kind='committed')
 assert h.next_tick==doc['rest_clock'][0]+1
 # Stock controls share exact unperturbed owner; use unique maximal
 # chronological prefix, do not multiply owner evidence by source count.
 control=max((s['stock_control']['frames'] for s in doc['sources']),key=len)
 for s in doc['sources']:
  ff=s['stock_control']['frames'];assert digest(ff)==digest(control[:len(ff)])
 assert [f['tick'] for f in control]==list(range(h.next_tick,h.next_tick+len(control)))
 out=dict(seed=seed,archive_sha=a['raw_sha'],warmup_ticks=len(warm),history_sha=h.seal,held_unique_horizon=len(control),warmup_masks=[sum(1<<z for z,v in enumerate(events(f,f['tick'],4,2)) if v) for f in warm],held_masks=[sum(1<<z for z,v in enumerate(events(f,f['tick'],4,2)) if v) for f in control],sources=[],added_native_ticks=0)
 for s in doc['sources']:
  q=QualifiedPacket.issue(m,(*HOME,'sense','agent',s['source'],'patient'));before=q.packet.payload
  r=dict(source=s['source'],h_sha=q.packet.h_sha,variants={});out['sources'].append(r)
  for mode in ('fast','slow','mix'):
   z=select(q.packet.h()>0,tuple(doc['capacities']),safety(s['initial_chemistry']),h,mode)
   assert q.validate(m).payload==before
   if z['status']=='detached_hypothesis':
    z['baseline_opportunity']=replay_opportunity(z['baseline_demand'],control);z['adaptive_opportunity']=replay_opportunity(z['demand'],control)
   r['variants'][mode]=z
 return out
if __name__=='__main__':print(json.dumps([review(Path(p)) for p in sys.argv[1:]],indent=2))
