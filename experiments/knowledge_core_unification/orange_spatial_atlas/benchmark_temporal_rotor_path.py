"""A15 actual sensor path compression; local synthetic splice audit."""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.spatial.transform import Rotation
from .benchmark_hapt_atlas import load,PHRASES,HAPT_SHA
from .benchmark_hapt_rotors import unit
from .temporal_rotor_path import TemporalRotorPath,product
from .local_rotors import act,to_matrix

def run(path):
    events,users=load(path);rows=[]
    for u in users:
        for a in PHRASES:
            r=events[u,a];x=unit(r["before"][:,:3].mean(0));y=unit(r["after"][:,:3].mean(0))
            d=-.02*r["motion"][:,3:] # A14 FIT selected sign/no bias all splits
            p=TemporalRotorPath.encode(d);q=product(d);v=p.apply(x);full=act(q,x)
            # Equal effective DoF, more compact Euler path control (16*3).
            mats=[Rotation.from_matrix(to_matrix(z))for z in p.segments];ep=x.copy()
            for R in mats:ep=Rotation.from_euler("zyx",R.as_euler("zyx")).apply(ep)
            # Segment-local commuting summary with identical sequence dose.
            blocks=np.array_split(d,16);approx=x.copy()
            for b in blocks:approx=Rotation.from_rotvec(b.sum(0)).apply(approx)
            # Numerical counterfactual only: reverse one measured subpath.
            idx=int(np.argmax(p.counts));blocks[idx]=blocks[idx][::-1].copy()
            changed=p.revise_segment(idx,blocks[idx]);rebuild=TemporalRotorPath.encode(np.concatenate(blocks))
            assert np.array_equal(changed.segments,rebuild.segments)
            assert np.array_equal(changed.segments[np.arange(16)!=idx],p.segments[np.arange(16)!=idx])
            rows.append(dict(user_group=int(u),transition=int(a),samples=len(d),endpoint_error=float(np.linalg.norm(v-y)),
                 full_parity=float(np.max(abs(v-full))),euler_parity=float(np.max(abs(v-ep))),
                 reversed_segment_error=float(np.linalg.norm(p.reverse_order().apply(x)-y)),
                 approx_segment_error=float(np.linalg.norm(approx-y)),inverse_error=float(np.max(abs(p.undo(v)-x))),
                 float32_endpoint_error=float(np.linalg.norm(full-act(product(d.astype("float32")),x))),
                 preserved_coordinates=60,code_fp32_bytes=256,counts_uint16_bytes=32,
                 raw_steps_fp32_bytes=len(d)*12))
    return dict(scope="unique actual HAPT observed gyro trajectories; A14 FIT-selected sign/no bias reused post-hoc; segment splice numerical only",archive_sha=HAPT_SHA,
        events=len(rows),participants=len(users),rows=rows,
        summary={k:float(np.mean([r[k]for r in rows]))for k in ("endpoint_error","full_parity","euler_parity","reversed_segment_error","approx_segment_error","inverse_error","raw_steps_fp32_bytes")},
        total_preserved=sum(r["preserved_coordinates"]for r in rows),total_samples=sum(r["samples"]for r in rows))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hapt",type=Path,required=True);a=p.parse_args()
    d=run(a.hapt);Path(__file__).with_name("A15_RESULTS.json").write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:d[k]for k in ("summary","total_preserved","total_samples")},indent=2))
