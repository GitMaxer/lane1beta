"""Existing actual route capacities and current source support only; new
batch allocations are mathematical, not actual delivery/event claims."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from experiments.knowledge_core_unification.yellow.y525.redundancy import for_packet
def run(path,stage):
 raw=path.read_bytes();doc=json.loads(raw);seed=doc['seed'];assert doc['status']=='complete';m=Memory.acquire(world(seed+20000,12).body,('sense',),width=256,seed=seed);rows=[]
 for rec in doc['attempts']:
  q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{rec["source"]}','patient'));p=q.validate(m);pin=PacketPin.capture(q,m);assert rec['field_sha']==p.h_sha and rec['source_pin']==p.source_pin
  rep='simplex' if stage=='Y500' else 'real';plan=rec['representations'][rep]['plan'];assert plan['packet_pin']==p.source_pin
  original=tuple(tuple(tuple(b['positions']) for b in z) for z in plan['batches']);caps=tuple(c['k'] for c in doc['codecs'])
  rr=for_packet(q,m,pin,original,caps);row=dict(source=rec['source'],field_sha=p.h_sha,source_pin=p.source_pin,columns=[asdict(x) for x in rr])
  rows.append(row)
 return dict(seed=seed,stage=stage,archive_sha=sha256(raw).hexdigest(),rows=rows)
def summary(rows):
 cs=[c for r in rows for c in r['columns']];base=[n for c in cs for n in c['profile_base']];new=[n for c in cs for n in c['profile_new']]
 return dict(sources=len(rows),columns=len(cs),batches=len(base),additional_observations=sum(len(c['added']) for c in cs),old_recoverable=sum(n==0 for n in base),new_recoverable=sum(n==0 for n in new),old_deficiency=sum(base),new_deficiency=sum(new),exact_columns=sum(c['exact'] for c in cs),checked=sum(c['checked'] for c in cs),fully_one_loss_robust_sources=sum(all(n==0 for c in r['columns'] for n in c['profile_new']) for r in rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 owners=[run(a.root/f'zap-{stage.lower()}'/f'{s}.json',stage) for stage,seeds in [('Y500',(28031,28033,28037)),('Y507',(28061,28063,28067))] for s in seeds]
 s={stage:summary([r for o in owners if o['stage']==stage for r in o['rows']]) for stage in ('Y500','Y507')}
 a.out.write_text(json.dumps(dict(scope='archive support geometry mathematical allocation, no delivered or observed added coordinates',summary=s,owners=owners),separators=(',',':'),allow_nan=False)+'\n');print(s)
