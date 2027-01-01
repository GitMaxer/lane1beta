"""Supplemental independently randomized source graph topology; no tuning."""
from pathlib import Path
from hashlib import sha256
from variant_world import create
from deep import Index,graph,dp,enumerate_paths,wire,verify
from experiments.knowledge_core_unification.hkb.contract import encode,require
out=[]
for seed in (71119,71123):
 w=create(seed);ix=Index(w['body'],w['scope']);rows=[]
 for q in w['queries']:
  g=graph(ix,q);r,c,m=dp(g);a,ae=enumerate_paths(g,False,emit_paths=False);b,be=enumerate_paths(g,True,emit_paths=False);require(a==b==r,'variant topology exact mismatch');raw=wire(ix,q,g,r,c);check=None
  if q['depth']==8 and q['kind']=='both_contexts':require(verify(w['body'],w['scope'],q,raw)==r,'variant proof mismatch');check=True;Path(f'variant-proof-{seed}.json').write_bytes(raw)
  rows.append(dict(index=q['index'],kind=q['kind'],depth=q['depth'],status=r['status'],count=r['count'],states=m['states'],edges=m['ops'],enum_visits=ae['visited'],bound_visits=be['visited'],wire_bytes=len(raw),proof_sha=sha256(raw).hexdigest(),verified=check))
 out.append(dict(seed=seed,width=w['width'],topology_sha=sha256(encode(sorted(w['links'].items()))).hexdigest(),rows=rows));print(seed,[(r['kind'],r['count']) for r in rows if r['depth']==8 and r['kind']=='all_four'],flush=True)
Path('variant-check.json').write_bytes(encode(out))
