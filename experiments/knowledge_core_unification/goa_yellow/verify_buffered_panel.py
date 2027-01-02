"""Independent actual current weighted representative oracle and digest parity."""
import argparse,json,os,sys
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations

def main():
 p=argparse.ArgumentParser();p.add_argument('--package-root',required=True,type=Path);p.add_argument('--reference',required=True,type=Path);p.add_argument('--raw',required=True,type=Path);p.add_argument('--chunks',required=True,type=Path);a=p.parse_args();sys.path.insert(0,str(a.package_root));os.environ['GOA_HKB_CORE_PATH']=str(a.reference)
 from experiments.knowledge_core_unification.goa_yellow.benchmark_large_cardinality_admission import fixture
 from experiments.knowledge_core_unification.goa_yellow.test_view_digest_stream import rename_fixture
 from experiments.knowledge_core_unification.goa_yellow.test_grouped_fact_masks import load_actual
 from experiments.knowledge_core_unification.goa_yellow.extraction import ExtractionBudget,extract_view,verify_current_view
 from benchmark_view_digest_buffered import SEEDS,CASES
 h,classify,R,B,e,v=load_actual();raw=json.loads(a.raw.read_text());chunks=json.loads(a.chunks.read_text());by=defaultdict(list);cg=defaultdict(list)
 for x in raw:by[(x['seed'],x['n'],x['family'],x['prefix'])].append(x)
 for x in chunks:cg[(x['seed'],x['n'],x['family'],x['prefix'])].append(x)
 for seed in SEEDS:
  for n,f,prefix in CASES:
   w,q,spec=fixture(h,R,n,f,seed);w,q=rename_fixture(h,w,q,prefix);eb=ExtractionBudget(max_work_units=10**8,max_edges=n,max_rows=n,max_nodes=n+16);view=extract_view(w,q,eb,owner=q.owner);assert view.complete and verify_current_view(w,view,eb,owner=q.owner).ok
   weights=Counter((x.subject,x.predicate,x.object,x.source) for x in view.edges)
   if f=='source_rich':
    assert len({x.source for x in view.edges})==n
    expected=max(Counter((x.subject,x.predicate,x.object) for x in view.edges).values())
   else:
    reps={}
    for x in view.edges:reps.setdefault((x.subject,x.predicate,x.object,x.source),x.id)
    keys=tuple(reps.values());k=len(keys);assert k<=512
    pclass=classify(w,scope=q.context,version=w.version,scope_version=q.expected_scope_version,keys=keys,budget=k+k*(k-1)//2);allowed={frozenset(x) for x in pclass.compatible};weighted={key:weights[prop] for prop,key in reps.items()}
    expected=max(sum(weighted[x] for x in qset) for z in range(k+1) for qset in combinations(keys,z) if all(frozenset(pair) in allowed for pair in combinations(qset,2)))
   key=(seed,n,f,prefix);rs=by[key];cs=cg[key];assert len(rs)==15 and len(cs)==4;digest=view.view_digest
   assert all(x['outcome']['count']==expected and x['outcome']['digest']==digest and x['outcome']['cert'] and x['full_result_parity'] for x in rs)
   assert len({x['outcome']['work'] for x in rs})==1 and all(x['digest']==digest for x in cs) and len({x['canonical_utf8_bytes'] for x in cs})==1
 print(dict(raw_rows=len(raw),chunk_rows=len(chunks),independently_exact_fixtures=len(by)))
if __name__=='__main__':main()
