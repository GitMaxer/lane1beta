import json,time,tracemalloc
from pathlib import Path
from scale_fixture import *
from adapter27 import Adapter
from search27 import panel,adjudicate
from tiled28 import *
from proof_only28 import verify_proof_only
from bench28 import get_theta,prof
from experiments.knowledge_core_unification.hkb.contract import encode,require
rows=[]
for seed in SCALES:
 w=build_scale(seed);a=Adapter(w,get_theta());queries={q['kind']:q for q in panel(w)}
 def sequence():
  yield 'initial',()
  yield from mutations(w)
 for phase,ops in sequence():
  if ops:a.update(ops)
  samples=sorted(Path('.').glob(f'certificate-{seed}-{phase}-*.json'))
  for path in samples:
   raw=json.loads(path.read_bytes());cert=raw['certificate'];kind=path.stem.split('-')[-1];q=queries[kind];p=prepare(a,q);(rank,stats),ns=prof(lambda:verify_proof_only(p,cert));require(same(rank,cert['final_rank']),'proof-only rank mismatch')
   f=adjudicate(p,q,cert['final_rank']);require(encode(f)==encode(raw['source_frame']),'proof-only current source frame mismatch')
   tracemalloc.start();d=verify_proof_only(p,cert);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
   rows.append(dict(seed=seed,phase=phase,kind=kind,ns=ns,peak=peak,stats=stats,cert_B=len(encode(cert)),frame_sha=sha256(encode(f)).hexdigest()));print(seed,phase,kind,ns/1e6,peak,stats,flush=True)
Path('proof-only.json').write_bytes(encode(rows))
