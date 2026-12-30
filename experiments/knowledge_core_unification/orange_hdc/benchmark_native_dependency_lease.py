"""Actual independent registry and original archived source bank dependency permits."""
import dataclasses,json,sys,time,statistics
from pathlib import Path
from types import SimpleNamespace
import panel as rp
from benchmark_prepared_fact_view import actual
from private_bank_dependency import build
from native_private_dependencies import Receipt,DependencyLeaseWindow,requalify
def make():
 q,f,qs=actual();d={z.source_id:z for z in rp.source_panel()};return SimpleNamespace(declared=d,query={a.source_id:(a,b)for a,b,op in qs},query_registry=q,fact_registry=f)
def run(raw,manifest):
 snap=build(raw.read_bytes(),json.loads(manifest.read_text()))[-1];deps={d.source:Receipt(d.source,d.revision,d.raw_sha,d.fact_digest)for d in snap.dependencies};rows=[]
 for rep in range(4):
    b=make()
    try:
      t=time.perf_counter();require0=all(requalify(b,d)for d in deps.values());assert require0;init=time.perf_counter()-t
      t=time.perf_counter();assert all(all(requalify(b,d)for d in deps.values())for _ in range(128));direct=time.perf_counter()-t
      t=time.perf_counter()
      with DependencyLeaseWindow(b,deps).scope()as w:
        acquire=time.perf_counter()-t;t=time.perf_counter();assert all(w.current()for _ in range(128));lease=time.perf_counter()-t
      assert not b.fact_registry._issued
      rows.append(dict(rep=rep,initial_s=init,direct_s=direct,lease_acquire_s=acquire,lease_checks_s=lease,complete_dependencies=len(deps),checks=128))
    finally:b.fact_registry.close()
 b=make()
 try:
    with DependencyLeaseWindow(b,deps).scope()as w:
      assert w.current();unrelated=next(v for v in b.query_registry._occ.values()if v.source_id not in deps);b.query_registry.revoke(unrelated.occurrence_id);assert not w.current()
    assert not b.fact_registry._issued
    with DependencyLeaseWindow(b,deps).scope()as w:assert w.current()
    assert not b.fact_registry._issued
    q=next(iter(deps));b.query_registry.revoke(b.query[q][0].occurrence_id)
    try:
      with DependencyLeaseWindow(b,deps).scope():raise AssertionError('stale history admitted')
    except (ValueError,RuntimeError):pass
    assert not b.fact_registry._issued
 finally:b.fact_registry.close()
 return dict(status='complete',rows=rows,median_paired_speedup=statistics.median(r['direct_s']/(r['lease_acquire_s']+r['lease_checks_s'])for r in rows),unrelated_mid_scope_refused=True,unrelated_fresh_scope_admitted=True,relevant_revocation_refused=True,all_released=True,no_native_return=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(Path(sys.argv[2]),Path(sys.argv[3])),indent=2)+'\n')
