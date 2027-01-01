import json
from pathlib import Path
from sole_world import create
from sole_deep import SoleSnapshot
from bench23 import qproof
from snapshot_graph import reconstruct,h
from experiments.knowledge_core_unification.hkb.contract import require
w=create(74101,'persistent');b=w['body'];s=SoleSnapshot(b,w['scope'],True)
q=next(q for q in w['queries'] if q['depth']==8 and q['kind']=='both_contexts')
r,ref=qproof(s,q);full=reconstruct(s.proof_snapshot,ref);orig=json.loads(Path('world-74101-persistent.json').read_bytes())['phases'][0];require(h(ref)==next(z['ref_sha'] for z in orig['rows'] if z['index']==q['index']) and h(s.proof_snapshot)==orig['snapshot_sha'],'initial transcript example mismatch')
for name,v in [('example-snapshot.json',s.proof_snapshot),('example-ref.json',ref),('example-full.json',full)]:require(len(v)<500000,'wire evidence cap');Path(name).write_bytes(v);print(name,len(v),h(v))
