"""Final expansion-preflight representative actual two-law source benchmark."""
from pathlib import Path
import json,statistics,tracemalloc,gc
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request
from ..purple_shared_law_jan01.benchmark import Arm,prefix_ops
from ..purple_shared_law_jan01.exchange import issue as baseline
from ..purple_shared_law_cache_jan01.cache import MetadataCache
from ..purple_multilaw_batch_jan01.exchange import issue as mixed,MAX_WIRE
from ..purple_multilaw_batch_jan01.benchmark import grouped,timed
from .wire import issue,pack,unpack,split,verify
from .benchmark import compression_panel

def run(seed=25019):
 w=World(seed);fit=224;cal=80;samples=w.held[:16];o=KnowledgeBody('dictionary-final-bound-'+str(seed),[i for s in w.fit[:fit]+w.cal[:cal]+samples for i in s.ids],SCHEMA,deep_limit=2048)
 w.install(o,w.fit[:fit],(0,1,2),'fit');w.install(o,w.cal[:cal],(0,1,2),'cal');a=Arm('shared_integer',o.dumps(),seed);del o;fr=a.fit(seed,(8,17));assert set(a.laws)=={8,17};c=MetadataCache(a.a,512<<10);ops=tuple(op for s in samples for op in prefix_ops(s));
 for i in range(0,len(ops),60):assert c.transact(ops[i:i+60]).status=='source_and_memory_current'
 q=tuple((request(s),f)for s in samples for f in (8,17));raw,_=mixed(c,a.laws,q);z,stats=issue(c,a.laws,q);assert unpack(z)==raw and verify(z,c,a.laws,q);parts=split(z);assert all(parts[f]==baseline(a.a,a.laws[f],p)for f,p in grouped(q).items())
 t1=[];t2=[]
 for _ in range(5):
  p,t=timed(lambda:pack(raw));assert p==z;t1.append(t);r,t=timed(lambda:unpack(z));assert r==raw;t2.append(t)
 peaks={}
 for k,fn in [('pack',lambda:pack(raw)),('unpack',lambda:unpack(z))]:
  gc.collect();tracemalloc.start();base=tracemalloc.get_traced_memory()[0];v=fn();cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop();peaks[k]=dict(peak_delta=peak-base,retained_delta=cur-base);del v
 # Tiny packed malicious reference expansion tries to repeat source receipt
 # 4096 times, but declared original size remains exact ordinary payload.
 d=decode(z,MAX_WIRE);d['rows'][0]['result']['source_pins']=[0]*4096
 try:unpack(encode(d));raise AssertionError('expansion budget failed open')
 except ValueError as exc:assert 'expanded row budget'in str(exc)
 d=decode(z,MAX_WIRE);d['tables']['factual'][0][1]['pins']=[0]*4096
 try:unpack(encode(d));raise AssertionError('factual expansion budget failed open')
 except ValueError as exc:assert 'expanded factual proof budget'in str(exc)
 return dict(seed=seed,status='complete',scope='known-qualified actual source final hardened decoder performance, not new independent accuracy',fitting=fr,canonical_bytes=len(raw),dictionary_bytes=len(z),stats=stats,pack_median_ms=statistics.median(t1),pack_max_ms=max(t1),unpack_median_ms=statistics.median(t2),unpack_max_ms=max(t2),peaks=peaks,compression=compression_panel(raw,z),bounded_expansion_attacks=2,legacy_exact=True,actual_verify=True)
if __name__=='__main__':
 x=run();Path(__file__).with_name('hardened.json').write_text(json.dumps(x,indent=2)+'\n');print(x['status'],x['canonical_bytes'],x['dictionary_bytes'],flush=True)
