import json,time
from pathlib import Path
from fixture27 import *
from adapter27 import *
from experiments.knowledge_core_unification.hkb.contract import encode,require
t=train();out=[]
for seed in SIZES:
 w=build(seed);a=Adapter(w,t);f=Adapter(w,t);old={p['phase']:p for part in (0,1) for p in json.loads(Path(f'world-{seed}-{part}.json').read_bytes())['phases']}
 prior=(a.A,a.O);priorf=(f.A,f.O)
 for phase,ops in mutations(w):
  d=a.update(ops);e=f.follow();require(a.manifest_sha==f.manifest_sha==old[phase]['manifest_sha'],'actual numeric reuse source manifest changed')
  expected=(phase not in ('new_role','new_context'),phase!='new_identity')
  ident=(a.A is prior[0],a.O is prior[1]);idf=(f.A is priorf[0],f.O is priorf[1]);require(ident==idf==expected and ident==(d['numeric_reuse']['pair'],d['numeric_reuse']['object_matrix']),'actual verified matrix identity reuse mismatch')
  out.append(dict(seed=seed,phase=phase,manifest_sha=a.manifest_sha,sender=d,follower=e,identity=ident));prior=(a.A,a.O);priorf=(f.A,f.O)
 print(seed,'exact actual reuse telemetry',flush=True)
Path('numeric-reuse-telemetry.json').write_bytes(encode(out))
