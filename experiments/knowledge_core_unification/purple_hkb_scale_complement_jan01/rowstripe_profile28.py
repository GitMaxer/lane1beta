import json,time,tracemalloc
from pathlib import Path
from scale_fixture import *
from adapter27 import Adapter
from search27 import panel,adjudicate
from tiled28 import *
from rowstripe28 import rowstripe
from packed28 import Packed
from bench28 import get_theta,prof
from experiments.knowledge_core_unification.hkb.contract import encode,require
from factor import sha
rows=[]
for seed in SCALES:
 w=build_scale(seed);a=Adapter(w,get_theta());z=Packed(a);old=json.loads(Path(f'world-{seed}-0.json').read_bytes())['phases'][0];require(a.manifest_sha==old['manifest_sha'],'actual source profile manifest mismatch')
 for q,x in zip(panel(w),old['queries'],strict=True):
  p=prepare(a,q);rank=dense(p);require(same(rank,x['rank']) and sha(adjudicate(p,q,rank))==x['frame_sha'],'untouched initial rank/frame differed')
  methods=[]
  for name,fun in [('dense',lambda:(dense(p),dict(coords=p.total()*len(p.ix)))),('tiled',lambda:tiled(p)),('rowstripe',lambda:rowstripe(p)),('packed',lambda:z.query(p))]:
   (r,c),ns=prof(fun);require(same(r,rank),'strong low-peak exact rank mismatch')
   tracemalloc.start();d=fun();_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
   methods.append(dict(method=name,rank=r,cost=c,ns=ns,peak=peak))
  rows.append(dict(seed=seed,kind=q['kind'],products=p.total(),frame_sha=x['frame_sha'],methods=methods));print(seed,q['kind'],[(m['method'],round(m['ns']/1e6,3),m['peak']) for m in methods],flush=True)
Path('rowstripe-profile.json').write_bytes(encode(rows))
