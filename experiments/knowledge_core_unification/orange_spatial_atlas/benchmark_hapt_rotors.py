"""A13 physical rotation hypothesis on raw HAPT gravity directions.
Transition annotation selects observation groups, no semantic discovery.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.spatial.transform import Rotation
from .benchmark_hapt_atlas import load,PHRASES,HAPT_SHA
from .local_rotors import fit_rotation,act,to_matrix

def unit(x):
    z=np.asarray(x);return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-12)

def error(p,y):return float(np.sqrt(np.mean(np.sum((p-y)**2,axis=1))))

def run(path):
    events,users=load(path)
    pairs={(u,a):(unit(events[u,a]["before"][:,:3].mean(0)),unit(events[u,a]["after"][:,:3].mean(0)))for u in users for a in PHRASES}
    rows=[]
    for seed in range(8201,8213):
        rng=np.random.default_rng(seed);u=rng.permutation(users);splits=(u[:12],u[12:19],u[19:])
        for label in PHRASES:
            (x,y),(c,d),(h,k)=[tuple(np.stack([pairs[i,label][j]for i in ids])for j in (0,1))for ids in splits]
            mean=unit(y.mean(0));linear=np.linalg.solve(x.T@x+.01*np.eye(3),x.T@y)
            ctrl={"identity":lambda a:a,"mean":lambda a:np.broadcast_to(mean,a.shape),"ridge":lambda a:unit(a@linear)}
            cal_controls={n:error(p(c),d)for n,p in ctrl.items()};held_controls={n:error(p(h),k)for n,p in ctrl.items()}
            best=min(cal_controls,key=cal_controls.get)
            try:q=fit_rotation(x,y)
            except ValueError:
                rows.append(dict(seed=seed,label=label,status="rank_refused",best_control=best,held_control=held_controls[best]));continue
            R=Rotation.from_matrix(to_matrix(q.rotor));angles=R.as_euler("zyx")
            pred=act(q.rotor,h);ep=h@Rotation.from_euler("zyx",angles).as_matrix().T
            cal=error(act(q.rotor,c),d);held=error(pred,k)
            admitted=cal<=.95*cal_controls[best]
            rows.append(dict(seed=seed,label=label,status="admitted"if admitted else "cal_refused",
                 cal=cal,held=held,best_control=best,held_control=held_controls[best],cal_control=cal_controls[best],
                 held_controls=held_controls,condition=float(q.singular[-1]/q.singular[0]),
                 euler_parity=float(np.max(abs(pred-ep))),euler=error(ep,k),
                 correct_direction=int(np.sum(np.sum(pred*k,axis=1)>0)),count=len(k)))
    z=[r for r in rows if "held"in r];a=[r for r in z if r["status"]=="admitted"]
    return dict(scope="actual HAPT observed before/after gravity vectors and supplied transition groups, no native/semantic learning",
      archive_sha=HAPT_SHA,participants=len(users),rows=rows,summary=dict(panels=len(rows),fit=len(z),admitted=len(a),
      mean_rotor=float(np.mean([r["held"]for r in z])),mean_cal_selected_control=float(np.mean([r["held_control"]for r in z])),
      all_held_wins=sum(r["held"]<r["held_control"]for r in z),
      admitted_held_wins=sum(r["held"]<r["held_control"]for r in a),
      admitted_rotor=float(np.mean([r["held"]for r in a]))if a else None,
      admitted_control=float(np.mean([r["held_control"]for r in a]))if a else None,
      max_euler_parity=max(r["euler_parity"]for r in z)))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hapt",type=Path,required=True);a=p.parse_args()
    d=run(a.hapt);Path(__file__).with_name("A13_RESULTS.json").write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print(json.dumps(d["summary"],indent=2))
