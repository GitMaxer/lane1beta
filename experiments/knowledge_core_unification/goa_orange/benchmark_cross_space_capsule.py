"""Cold capsule vs equally compressed exact receipt archives.

Full HKB facts remain in a separate authoritative owner snapshot. The
capsule transports only recomputation manifest and expected digests.
Every detached process reads current support and re-fits the map exactly.
Synthetic rank-limited worlds stress sizes, not native or physical facts.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import median
import subprocess,sys,tempfile
from time import perf_counter
import zlib

import numpy as np

from .cross_space_ranked import align_ranked
from .cross_space_capsule import (
    MAGIC,dump_ranked_capsule,restore_ranked_capsule,full_receipt_baselines)
from .test_cross_space_ranked import rectangular_world


def raw_len(blob):
    return len(zlib.decompress(blob[len(MAGIC)+32:]))


def panel(seed,ds,dt,nfit,ncal):
    b,s,a,f,c,h,*_=rectangular_world(seed,ds=ds,dt=dt,nfit=nfit,ncal=ncal,nhold=8,
                            noise=.008 if max(ds,dt)>12 else .015,low_intrinsic=True)
    before=b.dumps()
    m=align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c,
                     ranks=(2,),tolerance=.045,min_cal_coverage=.30).candidate
    r=dict(seed=seed,source_width=ds,target_width=dt,fit=nfit,cal=ncal,status="denied"if m is None else "candidate_only")
    if m is None:return r
    t0=perf_counter();blob=dump_ranked_capsule(a,m);dump_s=perf_counter()-t0
    base,num=full_receipt_baselines(a,m)
    raw,br,nr=map(raw_len,(blob,base,num))
    t0=perf_counter();restored=restore_ranked_capsule(b,blob);restore_s=perf_counter()-t0
    assert restored.status=="current_candidate_only"
    assert restored.map.digest==m.digest and restored.map.support_digest==m.support_digest
    np.testing.assert_array_equal(restored.map.map.P,m.map.P)
    np.testing.assert_array_equal(restored.map.map.Q,m.map.Q)
    np.testing.assert_array_equal(restored.map.map.origin,m.map.origin)
    snapshot=b.snapshot()
    # Actual detached process, owner restored separately from its own
    # authorized snapshot. Snapshot bytes not added to carrier comparison.
    with tempfile.TemporaryDirectory()as d:
        root=Path(d);bp=root/"owner.hkb";cp=root/"map.capsule"
        bp.write_bytes(snapshot);cp.write_bytes(blob)
        t0=perf_counter()
        proc=subprocess.run([sys.executable,"-m","experiments.knowledge_core_unification.goa_orange.cross_space_capsule",
            "--body",str(bp),"--capsule",str(cp)],check=True,capture_output=True,text=True)
        detached_s=perf_counter()-t0
        out=json.loads(proc.stdout)
    assert out["status"]=="current_candidate_only"
    assert out["map_digest"]==m.digest and out["numeric_digest"]==m.map.digest
    assert out["support_digest"]==m.support_digest and not out["execution_permitted"]
    assert out["hkb_calls"]==restored.hkb_calls
    assert b.dumps()==before
    r.update(rank=m.map.effective_rank,unknown_rank=m.map.unknown_target_rank,map_bytes=m.map.map_bytes,
             capsule_bytes=len(blob),full_receipts_bytes=len(base),full_numeric_bytes=len(num),
             manifest_raw_bytes=raw,full_receipts_raw_bytes=br,full_numeric_raw_bytes=nr,
             authoritative_hkb_snapshot_bytes=len(snapshot),
             dump_s=dump_s,restore_s=restore_s,detached_s=detached_s,hkb_calls=restored.hkb_calls,
             detached_exact=True)
    # Scope-local staleness: unrelated held source query revocation is
    # outside support; relevant CAL source mutation must refuse.
    b.revoke(a.region("source").point(h[0]).pins[0])
    unrelated=restore_ranked_capsule(b,blob)
    assert unrelated.status=="current_candidate_only"and unrelated.map.digest==m.digest
    b.revoke(a.region("target").point(c[0]).pins[0])
    stale=restore_ranked_capsule(b,blob)
    assert stale.status=="stale_support_hkb"and stale.map is None
    r.update(unrelated_preserved=True,relevant_refused=True)
    return r


def summarize(rows):
    out=[]
    for ds,dt in ((6,4),(8,12),(64,64),(64,128)):
        r=[x for x in rows if x["source_width"]==ds and x["target_width"]==dt]
        q=[x for x in r if x["status"]=="candidate_only"]
        out.append(dict(source_width=ds,target_width=dt,panels=len(r),qualified=len(q),
               detached_exact=sum(x.get("detached_exact",False)for x in q),
               scoped_lifecycle_checks=sum(x.get("unrelated_preserved",False)+x.get("relevant_refused",False)for x in q),
               median_capsule_bytes=None if not q else median(x["capsule_bytes"]for x in q),
               median_receipt_baseline_bytes=None if not q else median(x["full_receipts_bytes"]for x in q),
               median_numeric_baseline_bytes=None if not q else median(x["full_numeric_bytes"]for x in q),
               median_receipt_ratio=None if not q else median(x["full_receipts_bytes"]/x["capsule_bytes"]for x in q),
               median_numeric_ratio=None if not q else median(x["full_numeric_bytes"]/x["capsule_bytes"]for x in q),
               median_restore_s=None if not q else median(x["restore_s"]for x in q),
               median_detached_s=None if not q else median(x["detached_s"]for x in q),
               median_dump_s=None if not q else median(x["dump_s"]for x in q),
               restored_hkb_calls=sum(x.get("hkb_calls",0)for x in q)))
    return out


if __name__=="__main__":
    rows=[panel(seed,ds,dt,nfit,ncal)for seed in (101,103,107)
          for ds,dt in ((6,4),(8,12),(64,64),(64,128))for nfit,ncal in ((12,4),(24,8),(48,16))]
    print(json.dumps(dict(version="goa.ranked-capsule.benchmark.v1",rows=rows,summary=summarize(rows)),
                     sort_keys=True,indent=2,allow_nan=False))
