"""Independent actual serialized chunk count/bound diagnostic (not timed)."""
import argparse,json,os,sys
from pathlib import Path
from hashlib import sha256

def main():
 p=argparse.ArgumentParser();p.add_argument('--package-root',required=True,type=Path);p.add_argument('--reference',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();sys.path.insert(0,str(a.package_root));os.environ['GOA_HKB_CORE_PATH']=str(a.reference)
 from experiments.knowledge_core_unification.goa_yellow.view_digest_buffered import canonical_buffered_chunks,POLICIES
 from experiments.knowledge_core_unification.goa_yellow.view_digest_stream import canonical_view_chunks
 from experiments.knowledge_core_unification.goa_yellow.benchmark_large_cardinality_admission import fixture
 from experiments.knowledge_core_unification.goa_yellow.test_view_digest_stream import rename_fixture
 from experiments.knowledge_core_unification.goa_yellow.test_grouped_fact_masks import load_actual
 from experiments.knowledge_core_unification.goa_yellow.extraction import ExtractionBudget,extract_view,verify_current_view
 from benchmark_view_digest_buffered import SEEDS,CASES
 h,o,R,B,e,v=load_actual();rows=[]
 for seed in SEEDS:
  for n,f,prefix in CASES:
   w,q,spec=fixture(h,R,n,f,seed);w,q=rename_fixture(h,w,q,prefix);eb=ExtractionBudget(max_work_units=10**8,max_edges=n,max_rows=n,max_nodes=n+16);view=extract_view(w,q,eb,owner=q.owner);assert view.complete and verify_current_view(w,view,eb,owner=q.owner).ok
   expected=view.view_digest;total=None
   for mode in ('lazy_fields','record_chunks',*POLICIES):
    chunks=(c.encode('utf-8') for c in canonical_view_chunks(view,mode)) if mode not in POLICIES else canonical_buffered_chunks(view,max_batch_bytes=POLICIES[mode][0],max_batch_rows=POLICIES[mode][1]);hsh=sha256();sz=mx=count=0
    for ch in chunks:sz+=len(ch);mx=max(mx,len(ch));count+=1;hsh.update(ch)
    assert hsh.hexdigest()==expected;assert total is None or total==sz;total=sz
    if mode in POLICIES:assert mx<=POLICIES[mode][0]
    rows.append(dict(seed=seed,n=n,family=f,prefix=prefix,mode=mode,canonical_utf8_bytes=sz,max_chunk_bytes=mx,chunk_count=count,digest=expected))
 a.output.write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
