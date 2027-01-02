"""G12 source-qualified mixed-query scopes, same rank rows and provenance."""
import json
from statistics import median
from time import perf_counter
import numpy as np
from .test_witnessed_metric import effect_world,KW,CONTEXTS
from .witnessed_metric import WitnessedMetricSession
from .compact_atlas import compact


def run():
    rows=[]
    for seed in (2111,2129,2153,2179,2203,2221):
        body,atlas,m,r,_,contexts,_=effect_world(seed,counts=(16,8,12,0,0));session=WitnessedMetricSession.fit(body,atlas,m,r['fit'],r['cal'],**{**KW,'seed':seed});before=body.dumps()
        groups=[];all_q=[];sets=[];shares=[]
        for j,c in enumerate(CONTEXTS):
            take=[i for i,v in enumerate(contexts['held'])if v==c];a=tuple(r['held'][i].left_anchor for i in take);q=tuple(r['held'][i].right_anchor for i in take)
            # Include a known explicitly missing candidate in one context as a
            # negative test; other queries must not inherit its refusal.
            if j==0:a+=('unknown-fixture',)
            groups.append((a,q,np.eye(2)[j]));all_q.extend(q);sets.extend([a]*len(q));shares.extend([np.eye(2)[j]]*len(q))
        union=tuple(dict.fromkeys(k for ss in sets for k in ss));scalar=[];fused=[]
        for _ in range(3):
            start=perf_counter();old=[session.rank(a,q,shares=c)for a,q,c in groups];scalar.append(perf_counter()-start)
            start=perf_counter();new=session.rank(union,tuple(all_q),shares=np.asarray(shares),candidate_sets=tuple(sets));fused.append(perf_counter()-start)
            assert new.results==tuple(r for p in old for r in p.results)
        assert body.dumps()==before
        assert all(r.status=='partially_admitted'for r in new.results[:len(groups[0][1])]) and all(r.status=='candidate_only'for r in new.results[len(groups[0][1]):])
        rows.append(dict(seed=seed,queries=len(all_q),exact_rank_rows=sum(len(r.candidates)for r in new.results),exact_refusals=sum(len(r.refusals)for r in new.results),separate_hkb_calls=sum(r.hkb_calls for r in old),scoped_hkb_calls=new.hkb_calls,separate_hkb_inspected=sum(r.hkb_inspected for r in old),scoped_hkb_inspected=new.hkb_inspected,separate_ms=median(scalar)*1000,scoped_ms=median(fused)*1000,separate_compact_bytes=sum(len(compact(r))for r in old),scoped_compact_bytes=len(compact(new))))
    return dict(caveat='Actual HKB KnowledgeBody.read/Frame with synthetic effect worlds. Strong baseline already groups by shared context/candidate scope (two batches), one scoped union preserves exactly each rank, pins, roles and refusal. No source authority cache, no network/native/semantics claim. Byte counts serialized diagnostic receipts.',rows=rows,summary=dict(queries=sum(r['queries']for r in rows),exact_rank_rows=sum(r['exact_rank_rows']for r in rows),exact_refusals=sum(r['exact_refusals']for r in rows),separate_hkb_calls=sum(r['separate_hkb_calls']for r in rows),scoped_hkb_calls=sum(r['scoped_hkb_calls']for r in rows),median_speed=median(r['separate_ms']/r['scoped_ms']for r in rows),separate_compact_bytes=sum(r['separate_compact_bytes']for r in rows),scoped_compact_bytes=sum(r['scoped_compact_bytes']for r in rows)))

if __name__=='__main__':print(json.dumps(run(),indent=2))
