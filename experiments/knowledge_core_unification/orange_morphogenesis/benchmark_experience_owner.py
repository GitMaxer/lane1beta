"""Detached cold reference; paired seal/restore and real A/B read costs."""
import json
from time import perf_counter
from statistics import median
from ..hkb.bound_world import HOME,PATHS,calibration,read_packet,report
from ..hkb.trajectory import freeze
from .experience_owner import Owner,_open
from .test_experience_owner import fixture

def run(seed):
    o,parts,s,state=fixture(seed)
    t=perf_counter();r=o.acquire(*parts,expected_digest=o.digest());acquire=perf_counter()-t
    assert r["geometry_changed"] and r["geometry"]["source_pins_added"]==152
    for g in ("r","b"):
        o.observe(report("held-obs",g,"held",state),expected_digest=o.digest())
    cal,_,_=calibration(seed);p=freeze(cal,HOME,("a","b"));path=PATHS[0]
    q=read_packet("held");v=s.samples(0,1)[0].point
    reads=[]
    for _ in range(5):
        t=perf_counter();f=o.read(p,q,v,path);reads.append((perf_counter()-t)*1000)
        assert f.status=="inferred"
    t=perf_counter();prepared=o.prepare();prepare=perf_counter()-t
    hot=[]
    for _ in range(5):
        t=perf_counter();r=prepared.read(p,q,v,path);hot.append((perf_counter()-t)*1000)
        assert r==f
    t=perf_counter();clone=Owner.restore(o.snapshot());restore=perf_counter()-t
    assert clone.read(p,q,v,path)==f
    _,_,b,a,pins,_,_=_open(o.snapshot())
    return dict(seed=seed,source_count=len(b._active),geometry_pins=len(pins),
        bytes=len(o.snapshot()),body_journal_bytes=len(b.dumps()),
        body_archive_bytes=len(b.snapshot()),geometry_snapshot_bytes=len(a.snapshot().encode()),
        acquire_ms=acquire*1000,restore_ms=restore*1000,read_ms_median=median(reads),
        read_ms=reads,prepared_capture_ms=prepare*1000,
        prepared_read_ms=hot,prepared_median_ms=median(hot),exact_restore_read=True)

if __name__=="__main__":
    rows=[run(s) for s in (2046,2048)]
    print(json.dumps(rows,indent=2))
    with open("EXPERIENCE_OWNER_RESULTS.json","w") as f:json.dump(rows,f,indent=2,sort_keys=True)
