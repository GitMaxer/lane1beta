"""Detached exact HKB field provenance audit, no model features or native ticks."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y491.domain_adapter import FIT,CAL,HELD
p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--seal',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert json.loads(a.seal.read_text())['status']=='sealed';out=[]
for seed in FIT+CAL+HELD:
 d=json.loads((a.directory/f'{seed}.json').read_text());assert d['status']!='running'
 if d['status']!='complete':out.append(dict(owner=seed,status=d['status']));continue
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);name=np.random.default_rng(seed+123).permutation(sorted(w.states))[0];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',str(name),'patient'));packet=q.validate(m);assert packet.h_sha==d['source_field_sha'];out.append(dict(owner=seed,status='exact_source_field_SHA',h_sha=packet.h_sha,source_pin=packet.source_pin,positive=int((packet.h()>0).sum())))
a.out.write_text(json.dumps(dict(scope='reconstructed exact source field SHA; native episode before/after equality supplied by capture; no model inputs',owners=out),indent=2));print('exact',sum(r['status']=='exact_source_field_SHA' for r in out))
