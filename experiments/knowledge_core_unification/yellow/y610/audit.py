"""Independent compact audit of actual serial-vs-parallel same-owner hash receipts.
Full tensor bytes are deliberately not archived; exact native serial reference
was separately computed live before and after each same-snapshot comparison.
This audit checks all receipt pins, actual clocks/source/coverage and timing;
not a second offline tensor-byte reconstruction.
"""
import json,sys,hashlib,statistics,math
from pathlib import Path
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y557.plan import events
from experiments.knowledge_core_unification.yellow.y485.online import unpack
SEEDS=(28661,28663,28667);OFFSETS=(0,1,8);ORDER=('A1','B1','B2','A2')
def pin(s):return isinstance(s,str) and len(s)==64 and all(v in '0123456789abcdef' for v in s)
def audit(path):
 b=path.read_bytes();x=json.loads(b);assert x['seed'] in SEEDS
 if x['status']!='complete':return dict(seed=x['seed'],status=x['status'],raw_sha=hashlib.sha256(b).hexdigest(),error=x.get('error'),physical_ticks_recorded=x['physical_ticks'],samples_completed=len(x['samples']),authority=False)
 s=x['seed'];assert x['training_ticks']==20 and len(x['warmup'])==8 and len(x['frames'])==8 and x['physical_ticks']==36 and x['preview_ticks']==0
 assert [f['tick'] for f in x['warmup']]==list(range(21,29)) and [f['tick'] for f in x['frames']]==list(range(29,37)) and x['rest_clock']==[28,28]
 for f in x['warmup']+x['frames']:events(f,f['tick'],4,2);assert unpack(f['zone_state']).shape[0]==4
 w=world(s+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=s);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));assert x['source']==name and x['source_pin']==q.packet.source_pin and x['h_sha']==q.packet.h_sha
 assert [v['offset'] for v in x['samples']]==list(OFFSETS);rows=[]
 for y in x['samples']:
  assert y['mutation_free'] is True and y['physical_authority'] is False and y['before']==y['after'];p=y['before'];c=y['coverage'];assert all(pin(p[k]) for k in ('owner_sha','root_sha','rng_sha','weight_sha','h_sha','source_pin'))
  assert p['clock']==[28+y['offset']]*2 and p['chemistry']['tick']==28+y['offset'] and p['weight_sha']==x['weight_sha'] and p['h_sha']==x['h_sha'] and p['source_pin']==x['source_pin']
  assert all(type(v) is int and v>=0 for v in c.values()) and c['exact_tensor_types']<=c['tensors'] and c['exact_tensor_bytes']<=c['logical_bytes']
  assert [r['label'] for r in y['rows']]==list(ORDER) and all(r['sha']==p['owner_sha'] and r['seconds']>=0 and math.isfinite(r['seconds']) for r in y['rows']);assert y['rows'][0]['backend']==y['rows'][3]['backend']=='reference' and all(r['backend'] in ('c_exact','reference_unsupported') for r in y['rows'][1:3]);a1,b1,b2,a2=[r['seconds'] for r in y['rows']];A=statistics.median((a1,a2));B=statistics.median((b1,b2));rows.append(dict(offset=y['offset'],owner_sha=p['owner_sha'],root_sha=p['root_sha'],rng_sha=p['rng_sha'],clock=p['clock'],coverage=c,reference_seconds=[a1,a2],proposed_seconds=[b1,b2],proposed_backends=[r['backend'] for r in y['rows'][1:3]],median_reference=A,median_proposed=B,ratio=A/B,paired_savings=[a1-b1,a2-b2],export_seconds=y['export_seconds'],version_entries=y['version_entries']))
 assert len({r['owner_sha'] for r in rows})==3 and len({r['root_sha'] for r in rows})==3
 return dict(seed=s,status='complete',raw_sha=hashlib.sha256(b).hexdigest(),physical_ticks=36,preview_ticks=0,actual_samples=3,live_digest_comparisons=12,reference_boundary_hashes=6,source_h_unchanged=True,learned_unchanged=True,full_read_only_owner_rollback=True,samples=rows,scope='same snapshot live serial reference parity, no independent offline tensor bytes retained')
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
