"""Actual HKB typed report trajectory fixtures using pinned real descriptors."""
import argparse,json
from pathlib import Path
from itertools import combinations
from fractions import Fraction
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import encode
from .benchmark_report_availability import fixture
from .current_report_trajectory import current_report_trajectories
from .current_report_batch_serving import serve_current_report_batches
from .current_report_relation_atlas import read_report_endpoint
from .test_current_report_trajectory import equivalent
from .benchmark_current_report_relation_atlas import same

def paths_of(req):
    contexts=tuple(x.context for x in req);n=len(contexts)
    # Explicit fixture order, deliberately not chronological or semantic.
    paths=list(combinations(contexts,3))
    for L in (4,6,8,12):
        if L<=n:
            for i in range(min(n,6)):paths.append(tuple((contexts+contexts)[i:i+L]))
    # Include reversed order and a full-span path in each direction without
    # exceeding the 256 path cap; stable deterministic prefix.
    paths.extend(tuple(reversed(p))for p in paths[:max(2,min(6,256-len(paths)))])
    paths=list(dict.fromkeys(paths))[:256];assert len(paths)<=256 and sum(map(len,paths))<=2048
    return tuple(paths)

def case(root,meta,scenario):
    b,req,raw,ix,_,_,mg,n=fixture(root,meta,'admit'if scenario=='random30'else'withdraw')
    ns=b._owner.namespace;contexts=tuple(q.context for q in req);groups=tuple(sorted({r['group']for r in raw if r['source']in b._active}))
    if scenario=='complementary':
        ci={c:i%3 for i,c in enumerate(contexts)};gi={g:(i%3 if len(groups)>=12 else i if i<3 else 3)for i,g in enumerate(groups)}
        for r in raw:
            if r['source']in b._active and ci[r['context']]==gi[r['group']]:b.revoke(_receipt(b._active[r['source']][0]))
    elif scenario=='unknown_conflict':
        r=next(r for r in raw if r['source']in b._active and r['context']==contexts[0]);x=dict(r);x['source']='conflict:'+r['source'];x['after']={k:[.1,.2,.7]for k in r['after']};b.write(encode(x))
        for r in raw:
            if r['source']in b._active and r['context']==contexts[-1]:b.revoke(_receipt(b._active[r['source']][0]))
    paths=paths_of(req);snapshot=b.dumps()
    a=current_report_trajectories(b,ns,req,paths,min_groups=mg,mode='integer_cached');uncached=current_report_trajectories(b,ns,req,paths,min_groups=mg,mode='integer');d=current_report_trajectories(b,ns,req,paths,min_groups=mg,mode='direct')
    assert all(equivalent(x,y)for x,y in zip(a.results,d.results,strict=True));assert all(equivalent(x,y)for x,y in zip(a.results,uncached.results,strict=True));assert (a.hkb_calls,a.raw_source_reads,a.raw_source_bytes,a.frame_bytes)==(d.hkb_calls,d.raw_source_reads,d.raw_source_bytes,d.frame_bytes)
    cold=current_report_trajectories(KnowledgeBody.loads(b.dumps()),ns,req,paths,min_groups=mg,mode='integer_cached');assert all(equivalent(x,y)for x,y in zip(a.results,cold.results,strict=True))
    ep=tuple(dict.fromkeys((p[0],p[-1])for p in paths));e=serve_current_report_batches(b,ns,req,(ep,),min_groups=mg,mode='auto')
    byep={(x,y):v for x,y,v in e.result.results};assert all(same(v.direct_endpoints,byep[v.path[0],v.path[-1]])for v in a.results)
    reads={q.context:read_report_endpoint(b,ns,q,allow_unavailable=True)for q in req}
    obs={c:{g:x for g,x,_ in r.values}for c,r in reads.items()};rows=[];num=0
    for v in a.results:
        p=v.path
        expected=tuple(sorted(set.intersection(*(set(obs[c])for c in p))))
        assert v.common_groups==expected
        full=v.status=='reported_common_group_trajectory_only';edges=all(x.status=='reported_numeric_candidate_only'for x in v.independent_edges);direct=v.direct_endpoints.status=='reported_numeric_candidate_only'
        naive_diff=direct_diff=rounded_diff=None
        if full:
            ey=tuple(sum((Fraction(obs[p[-1]][g][j])-Fraction(obs[p[0]][g][j])for g in expected),Fraction(0))/len(expected)for j in range(len(v.displacement)))
            assert np.array_equal(np.asarray(v.displacement),np.asarray(tuple(map(float,ey))))
            if not v.independent_exact_equal_to_common:
                naive_diff=float(np.linalg.norm(np.asarray(v.independent_exact_sum)-v.displacement))
            else:naive_diff=0.
            if not v.direct_exact_equal_to_common:direct_diff=float(np.linalg.norm(np.asarray(v.direct_endpoints.displacement)-v.displacement))
            else:direct_diff=0.
            rounded_diff=float(np.linalg.norm(np.asarray(v.rounded_common_step_sum)-v.displacement));num+=1
        rows.append(dict(seed=meta['seed'],source=meta['source'],target=meta['target'],scenario=scenario,path=p,path_length=len(p),status=v.status,
            common_groups=len(v.common_groups),edge_groups=tuple(len(x.actual_groups)for x in v.independent_edges),direct_groups=len(v.direct_endpoints.actual_groups),all_edges_qualified=edges,direct_qualified=direct,
            independent_exact_equal=v.independent_exact_equal_to_common,direct_exact_equal=v.direct_exact_equal_to_common,independent_difference=naive_diff,direct_difference=direct_diff,rounded_common_difference=rounded_diff,exact_common_oracle=full,
            exact_cold=True,exact_direct_mode=True,execution_permitted=False))
    assert b.dumps()==snapshot
    # Compare one explicit longest path against cheapest endpoint-only read.
    path=max(paths,key=len);single=current_report_trajectories(b,ns,req,(path,),min_groups=mg);ed=serve_current_report_batches(b,ns,req,(((path[0],path[-1]),),),min_groups=mg)
    a0=a.results[paths.index(path)];assert equivalent(a0,single.results[0]);assert same(a0.direct_endpoints,ed.result.results[0][2])
    # Intermediate-only revision may alter steps and source proof, while
    # telescoping endpoint displacement unchanged if group availability unchanged.
    mid=contexts[1];r=next(r for r in raw if r['source']in b._active and r['context']==mid)
    x=dict(r);x['revision']=1;x['after']={k:[.95*y+.05/3 for y in vv]for k,vv in x['after'].items()};b.write(encode(x),expected_prior=0)
    z=current_report_trajectories(b,ns,req,paths,min_groups=mg);unrelated=intermediate=intermediate_changed=0
    for v,w in zip(a.results,z.results,strict=True):
        if mid not in v.path:assert equivalent(v,w);unrelated+=1
        elif mid not in (v.path[0],v.path[-1])and v.status=='reported_common_group_trajectory_only' and w.status==v.status:
            assert v.common_groups==w.common_groups;assert np.asarray(v.displacement,dtype='<f8').tobytes()==np.asarray(w.displacement,dtype='<f8').tobytes()
            assert v.decision_sha!=w.decision_sha;intermediate+=1
            if np.asarray(v.same_group_steps,dtype='<f8').tobytes()!=np.asarray(w.same_group_steps,dtype='<f8').tobytes():intermediate_changed+=1
    summary=dict(seed=meta['seed'],source=meta['source'],target=meta['target'],scenario=scenario,paths=len(paths),full_qualified=num,exact_cold=len(paths),
        source_calls=a.hkb_calls,raw_reads=a.raw_source_reads,raw_bytes=a.raw_source_bytes,frame_bytes=a.frame_bytes,cached_ms=a.elapsed_ms,cached_prep=a.preparation_ms,cached_compute=a.computation_ms,cached_bytes=a.logical_numeric_bytes,cache_entries=a.subset_cache_entries,cache_hits=a.subset_cache_hits,cache_bytes=a.subset_cache_bytes,receipt_cache_entries=a.receipt_cache_entries,receipt_cache_hits=a.receipt_cache_hits,receipt_cache_index_bytes=a.receipt_cache_index_bytes,request_cache_manifest_bytes=a.request_cache_manifest_bytes,integer_ms=uncached.elapsed_ms,integer_prep=uncached.preparation_ms,integer_compute=uncached.computation_ms,integer_bytes=uncached.logical_numeric_bytes,
        direct_mode_ms=d.elapsed_ms,direct_mode_prep=d.preparation_ms,direct_mode_compute=d.computation_ms,direct_endpoint_ms=e.result.elapsed_ms,direct_endpoint_calls=e.result.hkb_calls,direct_endpoint_raw=e.result.raw_source_reads,direct_endpoint_raw_bytes=e.result.raw_source_bytes,
        longest_path=len(path),longest_calls=single.hkb_calls,longest_raw=single.raw_source_reads,longest_ms=single.elapsed_ms,endpoint_only_calls=ed.result.hkb_calls,endpoint_only_raw=ed.result.raw_source_reads,endpoint_only_ms=ed.result.elapsed_ms,
        unrelated_revision_parity=unrelated,intermediate_proof_changed_endpoint_equal=intermediate,intermediate_steps_changed=intermediate_changed)
    return rows,summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shards',type=Path,required=True);a=p.parse_args();m=json.loads((a.shards/'manifest.json').read_bytes());rows=[];summaries=[];seen=set()
    for c in m['cases']:
        if c['seed']in seen:continue
        if 'outer_sha'in m and c['source']!=('phone'if len(seen)%2==0 else'watch'):continue
        seen.add(c['seed'])
        for scenario in ('actual','random30','complementary','unknown_conflict'):
            r,v=case(a.shards,c,scenario);rows.extend(r);summaries.append(v)
        print(c['seed'],c['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version='goa.reported-trajectory.v1',manifest=m,rows=rows,summaries=summaries),sort_keys=True,allow_nan=False))
