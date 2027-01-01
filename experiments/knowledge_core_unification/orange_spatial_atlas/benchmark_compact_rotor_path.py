"""A16 actual source trajectory compact geometric endpoint controls."""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.spatial.transform import Rotation
from .benchmark_hapt_atlas import load,PHRASES,HAPT_SHA
from .benchmark_hapt_rotors import unit
from .temporal_rotor_path import TemporalRotorPath
from .compact_rotor_path import pack_path,unpack_path,path_bound
from .local_rotors import to_matrix

def run(path):
    events,users=load(path);rows=[]
    for u in users:
        for a in PHRASES:
            r=events[u,a];x=unit(r["before"][:,:3].mean(0));y=unit(r["after"][:,:3].mean(0))
            p=TemporalRotorPath.encode(-.02*r["motion"][:,3:]);v=p.apply(x)
            blob=pack_path(p);q=unpack_path(blob);w=q.apply(x);bound=path_bound(p,q)
            assert np.linalg.norm(w-v)<=bound+1e-12
            # 3 Euler angles, quantized at same 16bit per angle.
            # Smaller payload; loses signed Spin lift but physical endpoint
            # is a strong comparison, not a strawman.
            ep=x.copy();eps=0.
            for z in p.segments:
                R=Rotation.from_matrix(to_matrix(z));ang=R.as_euler("zyx")
                enc=np.rint(ang/np.pi*32767).astype("<i2")
                R2=Rotation.from_euler("zyx",enc.astype(float)/32767*np.pi);ep=R2.apply(ep)
                eps+=float((R2*R.inv()).magnitude())
            assert np.linalg.norm(ep-v)<=eps+1e-12
            rows.append(dict(user_group=int(u),transition=a,reference_error=float(np.linalg.norm(v-y)),
                packed_error=float(np.linalg.norm(w-y)),packed_endpoint_delta=float(np.linalg.norm(w-v)),
                euler_error=float(np.linalg.norm(ep-y)),euler_endpoint_delta=float(np.linalg.norm(ep-v)),
                packed_bound=bound,euler_bound=eps,bytes=len(blob),euler_wire_equivalent=164,full_fp32_wire_equivalent=324))
    return dict(scope="unique actual HAPT observed trajectories, quantized geometric path not lossless raw",archive_sha=HAPT_SHA,
        participants=len(users),events=len(rows),rows=rows,
        summary={k:float(np.mean([r[k]for r in rows]))for k in ("reference_error","packed_error","packed_endpoint_delta","euler_error","euler_endpoint_delta","packed_bound","euler_bound")},
        max_packed_endpoint_delta=max(r["packed_endpoint_delta"]for r in rows),max_euler_endpoint_delta=max(r["euler_endpoint_delta"]for r in rows))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hapt",type=Path,required=True);a=p.parse_args()
    d=run(a.hapt);Path(__file__).with_name("A16_RESULTS.json").write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:d[k]for k in ("summary","max_packed_endpoint_delta","max_euler_endpoint_delta")},indent=2))
