"""Exact wire benchmark over actual two-chart Wave15A shared core."""
import json,zlib
from pathlib import Path
from statistics import median
from time import perf_counter
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import HOME,ROLES,PATHS,calibration,read_packet,report
from ..hkb.trajectory import freeze
from ..global_merge.experience_core import ExperienceCore,Experience
from .test_experience_owner import fixture
from .test_selective_owner import second_parts
from .receipt_transport import Table,pack,unpack


def run(seed):
    _,p,s,state=fixture(seed)
    b=KnowledgeBody("transport",[f"sample-{i}" for i in range(160)]+["sensor","held"],
                    {"sense":ROLES})
    c=ExperienceCore(b,"transport-geometry",scope=HOME[0])
    def exp(rows):return tuple(Experience(e.packet,e.sensor,e.view64) for e in rows)
    first=c.acquire(HOME[1],"sensor",*(exp(r) for r in p),expected_digest=c.digest())
    assert first["geometry_changed"]
    cat,_=c.views();second=second_parts(s,state,cat)
    born=c.acquire(HOME[1],"sensor",*(exp(r) for r in second[:3]),protect=exp(second[3]),expected_digest=c.digest())
    assert born["geometry_changed"]
    c.revise(tuple(report("held-obs",g,"held",state) for g in ("r","b")),expected_digest=c.digest())
    cat,_=c.views()
    cal,_,_=calibration(seed);program=freeze(cal,HOME,("a","b"))
    generation=c.digest();t=Table.from_core(c)
    table_raw=t.wire();table_z=zlib.compress(table_raw,6)
    receiver=Table.restore(zlib.decompress(table_z),generation)
    views=[w.point for w in s.samples(0,40) if cat.route(w.point,HOME[1]).status=="routed"][:12]
    assert len(views)==12
    result=[];prev=None
    for i,view in enumerate(views):
        q=read_packet("held",provenance=f"transport-{i}")
        f=c.read(q,view,program,PATHS[i%4])
        assert f.status=="inferred"
        raw=f.wire();assert len(raw)>65536
        start=perf_counter();packed=pack(raw,t,current_generation=generation);encode_ms=(perf_counter()-start)*1000
        start=perf_counter();unpacked=unpack(packed,receiver,current_generation=generation);decode_ms=(perf_counter()-start)*1000
        assert unpacked==raw
        z=zlib.compress(raw,6);zp=zlib.compress(packed,6)
        assert zlib.decompress(z)==raw and unpack(zlib.decompress(zp),receiver,current_generation=generation)==raw
        # Stronger baseline: prior current frame tail as DEFLATE dictionary.
        if prev is None:zd=z
        else:
            encoder=zlib.compressobj(6,zdict=prev[-32768:])
            zd=encoder.compress(raw)+encoder.flush()
            decoder=zlib.decompressobj(zdict=prev[-32768:])
            assert decoder.decompress(zd)+decoder.flush()==raw
        prev=raw
        result.append(dict(raw=len(raw),zlib=len(z),rolling_zlib=len(zd),packed=len(packed),
                           packed_zlib=len(zp),encode_ms=encode_ms,decode_ms=decode_ms))
    assert c.digest()==generation
    return dict(seed=seed,active_pins=len(t.entries),table_bytes=len(table_raw),table_zlib_bytes=len(table_z),
                rows=result,summary={k:sum(r[k] for r in result) for k in ("raw","zlib","rolling_zlib","packed","packed_zlib")}|
                dict(median_encode_ms=median(r["encode_ms"] for r in result),median_decode_ms=median(r["decode_ms"] for r in result)))

if __name__=="__main__":
    rows=[run(s) for s in (2046,2048)]
    print(json.dumps(rows,indent=2))
    Path("RECEIPT_TRANSPORT_RESULTS.json").write_text(json.dumps(rows,indent=2,sort_keys=True)+"\n")
