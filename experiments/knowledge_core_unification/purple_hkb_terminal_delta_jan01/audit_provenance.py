from pathlib import Path
from dataclasses import asdict
from large_world import create
from terminal_delta import TerminalDelta,can_reuse
from bench22 import mutations
from snapshot_graph import GraphSnapshot
from experiments.knowledge_core_unification.hkb.contract import encode,require
from factor import sha
w=create(73109);b=w['body'];d=TerminalDelta(b,w['scope']);old=GraphSnapshot(b,w['scope']);ops=next(v for n,v in mutations(w) if n=='terminal_revision');before=d.state;old_slots=d.slot_index;old_terms=d.terminals;old_pins=d.cache_pins;delta=d.update(ops);old.follow_current();require(d.proof_snapshot==old.proof_snapshot,'actual source snapshot mismatch');changed=set(delta['changed_terminal_keys']);rows=[]
for k,v in sorted(d.terminals.items()):
 p=d.slot_index.get(k);q=old_slots.get(k);cached=d.cache_pins.get(k);prior=old_pins.get(k);reuse=sha(k) not in changed;rows.append(dict(key=k,reused=reuse,prior_page_pin=None if q is None else q.page_pin,current_page_pin=None if p is None else p.page_pin,same_page_object=q is not None and p is not None and q.page is p.page,prior_slot=None if q is None else (q.slot.mask,q.slot.proof),current_slot=None if p is None else (p.slot.mask,p.slot.proof),prior_cache_pin=None if prior is None else asdict(prior),current_cache_pin=None if cached is None else asdict(cached),source_pins=v[-1]['pins'],proof_sha=sha(v[-1])))
 if reuse:require(q is not None and p is not None and q.page is p.page and prior==cached,'reused terminal provenance mismatch')
Path('provenance-audit.json').write_bytes(encode(dict(seed=w['seed'],before=before,after=d.state,delta=delta,records=rows,snapshot_sha=d.snapshot_sha)));print(len(rows),sum(r['reused'] for r in rows),flush=True)
