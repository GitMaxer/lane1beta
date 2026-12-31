"""Wave19C2 — fixed energy per adaptive typed subspace with radial confidence.

Ordinary unit-normalized superposition can rescale identity even if its raw
block is unchanged. Each observed rank block gets one additional orthogonal
radial coordinate; its signal and residual radius live on the same sphere.
Stable identity/marker block amplitude and direction are exact across context.
FIT-only scale + declared 5% slack; unsupported magnitude refuses, no clipping.
No new physical state or native learning is asserted by detached geometry.
"""
from dataclasses import dataclass
from hashlib import sha256
import json,math
import numpy as np
from ..blue_wave18_ca3_source_gate.gate import require
from .factor_frame import fit as linear_fit,features,NAMES
from .authority import issue,current,assert_issued
@dataclass(frozen=True)
class Sphere:
    frame:object
    radii:tuple
    bounds:tuple
    def digest(self):return sha256(json.dumps(dict(frame=self.frame.digest(),radii=self.radii,bounds=self.bounds),sort_keys=True,separators=(',',':')).encode()).hexdigest()

def fit(source,visible,seed):
    frame=linear_fit(source,visible,seed);E=np.concatenate([np.asarray(b.embedding)for b in frame.blocks],axis=1)
    k=len(frame.blocks);require(E.shape[1]+k<=64,'bounded radial expansion')
    # Draw orthogonal complement only, no overlapping coordinate.
    R=np.random.default_rng(seed+433).normal(size=(64,k));R-=E@(E.T@R);Q=np.linalg.qr(R)[0];require(np.max(abs(E.T@Q))<1e-10,'orthogonal radial axes')
    X=[dict(zip(NAMES,features(source,v),strict=True))for v in visible];bounds=[]
    for b in frame.blocks:
        basis=np.asarray(b.basis);mu=np.asarray(b.mean)
        maximum=max(float(np.linalg.norm((x[b.name]-mu)@basis))for x in X)
        require(maximum>1e-10,'observed source fit radius')
        bounds.append(maximum*1.05)
    return issue(Sphere(frame,tuple(map(tuple,Q.T)),tuple(bounds)))

def encode(source,sphere,visible):
    frame=sphere.frame
    require(current(sphere,source,frame.source_pin)and current(frame,source,frame.source_pin),'current issued spherical source frame')
    f=dict(zip(NAMES,features(source,visible),strict=True));out=np.zeros(64);parts={};confidence={};k=len(frame.blocks)
    for i,b in enumerate(frame.blocks):
        basis=np.asarray(b.basis);E=np.asarray(b.embedding);u=np.asarray(sphere.radii[i]);y=(f[b.name]-np.asarray(b.mean))@basis/sphere.bounds[i];n=float(np.linalg.norm(y))
        req_tol=1e-10
        if n>1+req_tol:return 'unsupported_radius',None,None,None
        z=(E@y+u*math.sqrt(max(0.,1-n*n)))/math.sqrt(k)
        parts[b.name]=z;confidence[b.name]=n;out+=z
    require(abs(np.linalg.norm(out)-1)<1e-9,'unit energy and orthogonal blocks')
    return 'encoded',out,parts,confidence

def inverse(sphere,vector):
    assert_issued(sphere);x=np.asarray(vector,float);require(x.shape==(64,)and np.isfinite(x).all(),'finite source frame vector')
    E=np.concatenate([np.asarray(b.embedding)for b in sphere.frame.blocks]+[np.asarray(sphere.radii).T],axis=1)
    require(np.max(abs(E@(E.T@x)-x))<1e-8,'vector not in witnessed source frame')
    k=len(sphere.frame.blocks);out={}
    for i,b in enumerate(sphere.frame.blocks):
        a=np.asarray(b.embedding).T@x*math.sqrt(k)*sphere.bounds[i];q=np.asarray(sphere.radii[i])@x*math.sqrt(k)
        require(q>=-1e-9 and abs((np.linalg.norm(a)/sphere.bounds[i])**2+q*q-1)<1e-8,'invalid block sphere')
        out[b.name]=a
    return out

def audit(seed,source,visible):
    sphere=fit(source,visible,seed);z={};refused=[];maxerr=0.;energy=[]
    for c in range(3):
        for x in range(3):
            for y in range(3):
                k=(x,y,c);s,v,parts,confidence=encode(source,sphere,k)
                if v is None:refused.append(k);continue
                back=inverse(sphere,v);f=dict(zip(NAMES,features(source,k),strict=True))
                for b in sphere.frame.blocks:
                    expected=(f[b.name]-np.array(b.mean))@np.array(b.basis);maxerr=max(maxerr,float(np.max(abs(back[b.name]-expected))))
                    energy.append(float(np.linalg.norm(parts[b.name])))
                z[k]=(v,parts)
    pairs=[]
    for x in range(3):
        for y in range(3):
            for c in (1,2):
                k=(x,y,0);j=(x,y,c)
                if k not in z or j not in z:continue
                A=z[k][1];B=z[j][1];pairs.append(dict(vis=j,identity_exact=bool(np.array_equal(A['identity'],B['identity'])),marker_exact=bool(np.array_equal(A['marker'],B['marker'])),context_changed=bool(not np.array_equal(A['context'],B['context']))))
    if z:
        F=np.stack([v for v,_ in z.values()]);Q=np.linalg.qr(np.random.default_rng(seed+551).normal(size=(64,64)))[0];G=F@Q
        gram=float(np.max(abs(F@F.T-G@G.T)))
    else:gram=None
    return dict(seed=seed,frame=sphere.digest(),fit_rank={b.name:b.rank for b in sphere.frame.blocks},radial_axes=len(sphere.radii),total_dims=sum(b.rank for b in sphere.frame.blocks)+len(sphere.radii),qualified=len(z),refused=refused,inverse_max=maxerr,block_norm_min=min(energy)if energy else None,block_norm_max=max(energy)if energy else None,identity_exact=sum(p['identity_exact']for p in pairs),marker_exact=sum(p['marker_exact']for p in pairs),context_changed=sum(p['context_changed']for p in pairs),comparisons=len(pairs),dense_rotation_gram_error=gram,native_ticks=0)

if __name__=='__main__':
    import argparse
    from pathlib import Path
    from .fixture import design
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (11303,11311):
        r,s,b,p=design(seed);v=tuple(tuple(x['visible'])for x in r if x['split']=='train');rows.append(audit(seed,s,v));a.out.write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
