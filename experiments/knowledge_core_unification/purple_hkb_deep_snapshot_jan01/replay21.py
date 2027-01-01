"""Final hardened exact proof replay and retained snapshot memory by phase."""
import json,time
from pathlib import Path
from bench21 import mutations,stateproof,SEEDS
from variant_world import create
from snapshot_graph import GraphSnapshot,Receiver,reconstruct,h
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.body import _receipt
from world import packet,EMPTY
from panel import PRED
from experiments.knowledge_core_unification.hkb.contract import encode,require
out=[]
for seed in SEEDS:
 old=json.loads(Path(f'world-{seed}.json').read_bytes());w=create(seed);replica=create(seed);b=w['body'];s=GraphSnapshot(b,w['scope']);receiver=Receiver(b,w['scope'],s.proof_snapshot);ph=[]
 for name,ops in [('initial',())]+list(mutations(w))+[('same_cas_aba',None)]:
  if name=='same_cas_aba':
   loc=(w['scope'],w['contexts'][1],7);tag=w['scope'];node=w['nodes'][0][0];dest=w['nodes'][1][0];write=tuple(Write(packet(tag+'-atomic-aba',f'{tag}-atomic-aba-{g}',node,PRED[3],dest,EMPTY,w['edgefield'],loc),None) for g in (0,1));replica['body'].write(write);pins=tuple(_receipt(p) for p,r in replica['body'].owner._active.values() if r.event.endswith('-atomic-aba'));ops=write+tuple(Revoke(p) for p in pins)
  if ops:s.update(ops);receiver.advance(s.proof_snapshot);
  if ops and name!='same_cas_aba':replica['body'].write(ops)
  expected=next(p for p in old['phases'] if p['phase']==name);n=0
  for q in w['queries']:
   g,r,c,m,ref=stateproof(s,q);raw=reconstruct(s.proof_snapshot,ref);z=expected['rows'][q['index']];require(h(raw)==z['full_sha'] and h(ref)==z['ref_sha'],'final proof replay mismatch');require(receiver.verify(q,ref)==r,'final receiver mismatch');n+=1
  ph.append(dict(phase=name,replayed=n,retained=s.memory(),receiver_retained=receiver.index.memory()));print(seed,name,n,flush=True)
 out.append(dict(seed=seed,phases=ph))
Path('final-replay.json').write_bytes(encode(out))
