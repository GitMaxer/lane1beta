"""A11: exact source-scoped maintenance over pinned actual HAPT windows."""
from pathlib import Path
import argparse,json
from hashlib import sha256
import numpy as np
from .benchmark_hapt_atlas import load,descriptor,PHRASES,HAPT_SHA
from .geometry import Axis,Geometry,make_geometry
from .weighted_spectrum import WeightedGeometry
from .source_atlas import SourceAtlas,Observation

def witness(key,*arrays):
    h=sha256(key.encode())
    for a in arrays:
        b=np.ascontiguousarray(a,dtype="<f8");h.update(str(b.shape).encode());h.update(b.tobytes())
    return h.hexdigest()

def observation(key,vals,*raw):return Observation(key,witness(key,*raw),tuple(map(float,vals)))

def run(path):
    events,users=load(path);records=[(u,a,events[u,a])for u in users for a in PHRASES]
    rows=[]
    for seed,layout in ((8001,"local"),(8002,"bridge"),(8003,"dense")):
        b=make_geometry(seed,layout);g=WeightedGeometry(b,np.full(32,1/32))
        rng=np.random.default_rng(seed)
        e=Geometry(tuple(Axis(f"motion_channel_{i}",-1.,1.)for i in range(6)),rng.normal(size=(224,6)))
        o=SourceAtlas(g,e);leases={};original={};changes={}
        for i,(u,a,r) in enumerate(records):
            k=str(i);x,_=descriptor(r);p=observation(r["source"]+":base:full",x,r["before"],r["motion"],r["after"])
            m=r["motion"];split=len(m)//2;first=m[:split];last=m[split:]
            q=observation(r["source"]+":motion:first",np.tanh(first.mean(0)),first)
            # Actual narrower before sample, not a fabricated offset. This
            # is a correction to measurement window, not semantic correction.
            rr=dict(r,before=r["before"][-32:]);xx,_=descriptor(rr)
            p2=observation(r["source"]+":base:last32",xx,rr["before"],r["motion"],r["after"])
            q2=observation(r["source"]+":motion:last",np.tanh(last.mean(0)),last)
            l=o.register(k,p,extra=q);leases[k]=o.lease(k,512);original[k]=o.read(leases[k]);changes[k]=(p,p2,q,q2)
        protected=stale=retired=exact_prefix=unaffected=restored=0
        # Keep alternating rows entirely independent. Revise other half.
        for i in range(0,len(records),2):
            k=str(i);p,p2,q,q2=changes[k];old=leases[k]
            l,receipt=o.revise_base(old,p2);v=o.read(l)
            assert np.array_equal(v,g.encode(p2.values))
            protected+=receipt.protected_base_coordinates
            try:o.read(old)
            except ValueError:stale+=1
            else:raise AssertionError("stale lease accepted")
            try:o.lease(k,512)
            except ValueError:retired+=1
            else:raise AssertionError("retired extension accepted")
            try:o.revise_extra(l,q)
            except ValueError:retired+=1
            else:raise AssertionError("same witness accepted")
            l2=o.revise_extra(l,q2);w=o.read(o.lease(k,512));z=o.read(o.lease(k,256))
            assert np.array_equal(w[:64],v)and np.array_equal(w[:256],z);exact_prefix+=256
            assert np.array_equal(w[64:],e.encode(q2.values))
            l3,_=o.revise_base(l2,p)
            assert np.array_equal(o.read(l3),original[k][:64]);restored+=1
            try:o.read(old)
            except ValueError:stale+=1
            else:raise AssertionError("reverted source resurrected receipt")
        for i in range(1,len(records),2):
            k=str(i);assert np.array_equal(o.read(leases[k]),original[k]);unaffected+=512
        rows.append(dict(seed=seed,layout=layout,records=len(records),corrected=len(records)//2,
             protected_coordinates=protected,stale_rejections=stale,retired_extension_rejections=retired,
             exact_nested_prefix_coordinates=exact_prefix,independent_coordinates=unaffected,
             exact_base_reversions=restored))
    return dict(scope="actual HAPT observed window revisions; detached local owner, no external authentication/native execution",
      source="https://doi.org/10.24432/C54G7M",archive_sha=HAPT_SHA,participants=len(users),events=len(records),rows=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hapt",type=Path,required=True);a=p.parse_args()
    d=run(a.hapt);Path(__file__).with_name("A11_RESULTS.json").write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print(json.dumps(d,indent=2))
