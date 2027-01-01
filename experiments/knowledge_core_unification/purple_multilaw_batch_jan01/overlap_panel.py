"""Known-qualified actual source engineering replay, 0/50/100% prefix overlap.
Measures explicit legacy split conversion cost (not included in main wire-native issue timing)."""
from pathlib import Path
from time import perf_counter
import json,random
from ..hkb.body import KnowledgeBody
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request
from ..purple_shared_law_jan01.benchmark import Arm,prefix_ops
from ..purple_shared_law_jan01.exchange import issue as baseline
from ..purple_shared_law_cache_jan01.cache import MetadataCache
from ..purple_shared_law_cache_jan01.exchange import issue as single,verify as single_verify
from .exchange import issue,split,verify
from .benchmark import grouped,structure,timed

def run(seed=25019):
 w=World(seed);fit=224;cal=80;samples=w.held[:32];o=KnowledgeBody('multilaw-overlap-'+str(seed),[i for s in w.fit[:fit]+w.cal[:cal]+samples for i in s.ids],SCHEMA,deep_limit=2048)
 w.install(o,w.fit[:fit],(0,1,2),'fit');w.install(o,w.cal[:cal],(0,1,2),'cal');a=Arm('shared_integer',o.dumps(),seed);del o;fr=a.fit(seed,(8,17));assert set(a.laws)=={8,17};c=MetadataCache(a.a,512<<10);pops=tuple(op for s in samples for op in prefix_ops(s));
 for i in range(0,len(pops),60):assert c.transact(pops[i:i+60]).status=='source_and_memory_current'
 rows=[];rng=random.Random(seed)
 for n in (4,16):
  for overlap in (0,.5,1):
   k=int(n*overlap);left=samples[:n];right=samples[:k]+samples[n:n+n-k];q=tuple((request(s),8)for s in left)+tuple((request(s),17)for s in right);gs=grouped(q);laws=a.laws
   raw,stats=issue(c,laws,q);parts=split(raw);assert all(parts[f]==baseline(a.a,laws[f],z)for f,z in gs.items());separate_keys=sum(structure(a,z)['keys']for z in gs.values());separate_pages=sum(structure(a,z)['pages']for z in gs.values())
   for _ in range(3):
    order=rng.sample(('mixed','separate'),2);times={};ver={};splitms=None
    for p in order:
     if p=='mixed':
      (rew,st),times[p]=timed(lambda:issue(c,laws,q));parts2,splitms=timed(lambda:split(rew));assert parts2==parts;ok,ver[p]=timed(lambda:verify(rew,c,laws,q));assert ok
     else:
      z,times[p]=timed(lambda:{f:single(c,laws[f],r)for f,r in gs.items()});assert z==parts;ok,ver[p]=timed(lambda:all(single_verify(z[f],c,laws[f],r)for f,r in gs.items()));assert ok
    rows.append(dict(n=n,prefix_overlap=overlap,issue_ms=times,verify_ms=ver,split_ms=splitms,mixed_keys=stats['unique_source_keys'],separate_keys=separate_keys,mixed_pages=stats['numeric_page_groups'],separate_pages=separate_pages,mixed_wire=len(raw),separate_wire=sum(map(len,parts.values()))))
 return dict(seed=seed,kind='known-qualified engineering overlap stress, not new independent accuracy',fitting=fr,rows=rows,cache=c.accounting())
if __name__=='__main__':
 x=run();Path(__file__).with_name('overlap.json').write_text(json.dumps(x,indent=2)+'\n');print('complete',len(x['rows']),flush=True)
