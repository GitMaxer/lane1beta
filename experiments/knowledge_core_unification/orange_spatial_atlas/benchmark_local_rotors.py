"""A12 synthetic controlled rotation law, known endpoint source.
Matched effective DoF Euler/Givens is a mandatory strong control.
"""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .local_rotors import RotorField,axis_angle,fit_rotation,to_matrix,act

def field(ids,qs):
    a=np.tile([1.,0.,0.,0.],(16,1));m=np.zeros(16,bool);a[ids]=qs;m[ids]=True
    return RotorField(a,tuple(map(bool,m)))

def err(p,y):return float(np.sqrt(np.mean(np.sum((p-y)**2,axis=-1))))

def run():
    rows=[]
    for seed in range(8101,8113):
        rng=np.random.default_rng(seed)
        ai=np.arange(0,8);bi=np.arange(4,12)
        aq=axis_angle(rng.normal(size=(8,3)),rng.uniform(.4,1.3,8))
        bq=axis_angle(rng.normal(size=(8,3)),rng.uniform(.4,1.3,8))
        A,B=field(ai,aq),field(bi,bq);learned=[];cal_errors=[];shuffled=[]
        for ids,truth in ((ai,A),(bi,B)):
            x=rng.normal(size=(64,16,3));y=truth.apply(x)+rng.normal(0,.01,x.shape)
            q=[fit_rotation(x[:,i],y[:,i]).rotor for i in ids];L=field(ids,q)
            c=rng.normal(size=(32,16,3));cal_errors.append(err(L.apply(c),truth.apply(c)))
            learned.append(L)
            wrong=y[rng.permutation(len(y))]
            shuffled.append(field(ids,[fit_rotation(x[:,i],wrong[:,i]).rotor for i in ids]))
        a,b=learned;U,V=shuffled
        h=rng.normal(size=(128,16,3))
        true_ab=B.apply(A.apply(h));true_ba=A.apply(B.apply(h))
        p=b.compose(a).apply(h);rev=a.compose(b).apply(h)
        # Euler three stored angles via exact proper rotation matrix; same
        # effective degrees of freedom, not a weaker commuting control.
        def euler(field,x):
            z=x.copy()
            for i,on in enumerate(field.support):
                if on:
                    R=Rotation.from_matrix(to_matrix(field.values[i]))
                    angles=R.as_euler("zyx");z[:,i]=x[:,i]@Rotation.from_euler("zyx",angles).as_matrix().T
            return z
        ep=euler(b,euler(a,h))
        unaffected=np.logical_not(np.asarray(b.compose(a).support))
        assert np.array_equal(p[:,unaffected],h[:,unaffected])
        assert np.array_equal(rev[:,unaffected],h[:,unaffected])
        rows.append(dict(seed=seed,correct_ab=err(p,true_ab),correct_ba=err(rev,true_ba),
            reverse_ab=err(rev,true_ab),identity=err(h,true_ab),shuffled=err(V.compose(U).apply(h),true_ab),
            euler=err(ep,true_ab),euler_parity=float(np.max(abs(ep-p))),
            true_order_separation=err(true_ab,true_ba),protected_coordinates=int(len(h)*unaffected.sum()*3),
            inverse_error=float(np.max(abs(b.compose(a).invert().apply(p)-h))),
            cal_error=max(cal_errors),rotor_payload_fp32=64*4,euler_payload_fp32=48*4))
    return dict(scope="synthetic in-class 16 local rotations; learned from FIT paired vectors; not native",rows=rows,
       summary={k:float(np.mean([r[k]for r in rows]))for k in ("correct_ab","correct_ba","reverse_ab","identity","shuffled","euler","euler_parity","true_order_separation","inverse_error","cal_error")})

if __name__=="__main__":
    d=run();Path(__file__).with_name("A12_RESULTS.json").write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print(json.dumps(d["summary"],indent=2))
