"""A18: current topology and measured interval-derived recalibration."""
from pathlib import Path
import argparse,json
from hashlib import sha256
import numpy as np
from .benchmark_hapt_atlas import load,PHRASES,HAPT_SHA
from .source_rotor_path import SourceRotorSession,SegmentObservation
from .temporal_rotor_path import TemporalRotorPath
from .compact_rotor_path import unpack_path,path_bound
from .benchmark_hapt_rotors import unit

def obs(source,start,raw,calibration,bias):
    # Provenance of actual raw interval and explicitly declared transform.
    # This is a new derived measurement, not a second independent sensor.
    h=sha256(f"{source}|{start}|{len(raw)}|{calibration}".encode())
    h.update(np.asarray(raw,dtype="<f8").tobytes());h.update(np.asarray(bias,dtype="<f8").tobytes())
    return SegmentObservation(source,start,h.hexdigest(),-.02*(raw-bias))

def run(path):
    events,users=load(path);records=[(u,a,events[u,a])for u in users for a in PHRASES]
    session=SourceRotorSession();entries={}
    for i,(u,a,r)in enumerate(records):
        key=str(i);m=r["motion"][:,3:];source=r["source"];start=0;observations=[]
        chunks=np.array_split(m,16)
        for chunk in chunks:
            observations.append(obs(source,start,chunk,"raw-no-bias",np.zeros(3)));start+=len(chunk)
        l=session.register(key,observations);p=session.read(l);blob=session.read(l,packed=True)
        entries[key]=(l,p,blob,observations,chunks,r["before"][:,3:].mean(0))
    protected=packed_protected=stale=wrong_interval=retired=unchanged=restored=0
    bounds=[];deltas=[]
    for i in range(0,len(records),2):
        k=str(i);l,p,blob,o,chunks,bias=entries[k];idx=i%16
        old=o[idx];new=obs(old.source,old.start,chunks[idx],"static-bias-removed",bias)
        # Reversed/shifted geometry cannot claim same measured interval.
        bad=obs(old.source,old.start+1,chunks[idx],"static-bias-removed",bias)
        try:session.revise(l,idx,bad)
        except ValueError:wrong_interval+=1
        else:raise AssertionError("different interval accepted")
        n=session.revise(l,idx,new);q=session.read(n);bb=session.read(n,packed=True)
        oo=o.copy();oo[idx]=new
        ref=TemporalRotorPath.encode(np.concatenate([v.increments for v in oo]))
        assert np.array_equal(q.segments,ref.segments)
        assert np.array_equal(q.segments[np.arange(16)!=idx],p.segments[np.arange(16)!=idx])
        protected+=60
        # Unchanged segment payload bytes stay identical, excluding checksum.
        for j in range(16):
            if j!=idx:
                assert blob[36+7*j:43+7*j]==bb[36+7*j:43+7*j];packed_protected+=7
        assert n.topology==l.topology and n.content!=l.content
        try:session.read(l)
        except ValueError:stale+=1
        else:raise AssertionError("stale path accepted")
        try:session.revise(n,idx,old)
        except ValueError:retired+=1
        else:raise AssertionError("old calibration accepted")
        decoded=unpack_path(bb);bound=path_bound(q,decoded);r=records[i][2]
        x=unit(r["before"][:,:3].mean(0));delta=float(np.linalg.norm(q.apply(x)-decoded.apply(x)));assert delta<=bound+1e-12
        bounds.append(bound);deltas.append(delta)
        # Same actual samples and original transform, explicitly new derived
        # requalification stamp. Old lease must remain stale.
        revert=obs(old.source,old.start,chunks[idx],"raw-no-bias-requalified",np.zeros(3))
        v=session.revise(n,idx,revert)
        assert np.array_equal(session.read(v).segments,p.segments);restored+=1
        try:session.read(l)
        except ValueError:stale+=1
        else:raise AssertionError("reverted source resurrected receipt")
    for i in range(1,len(records),2):
        l,p,blob,*_=entries[str(i)]
        assert np.array_equal(session.read(l).segments,p.segments) and session.read(l,packed=True)==blob;unchanged+=64
    return dict(scope="same real measured HAPT gyro intervals; derived calibration revision, no external authentication or physical counterfactual",
        archive_sha=HAPT_SHA,participants=len(users),events=len(records),corrected=restored,
        protected_coordinates=protected,protected_packed_bytes=packed_protected,stale_rejections=stale,
        wrong_interval_rejections=wrong_interval,retired_witness_rejections=retired,independent_coordinates=unchanged,
        max_packed_endpoint_delta=max(deltas),max_packed_bound=max(bounds))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hapt",type=Path,required=True);a=p.parse_args()
    d=run(a.hapt);Path(__file__).with_name("A18_RESULTS.json").write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print(json.dumps(d,indent=2))
