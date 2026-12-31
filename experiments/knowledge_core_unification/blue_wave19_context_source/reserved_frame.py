"""Wave19C5 — reserved radial residual manifold for append-only growth.

A fixed energy reserve is available from the outset; legacy sphere frames
cannot acquire it retroactively without migration. Source FIT typed blocks
remain untouched through growth. Independently witnessed new residual
directions rotate within a separate orthogonal reserve, preserving old
vectors byte-for-byte, stable identity/context amplitudes and unit norm.
Unknown residual/magnitude refuses. Detached source geometry only.
"""
from dataclasses import dataclass
from hashlib import sha256
import json,math
import numpy as np
from ..blue_wave18_ca3_source_gate.gate import require
from .factor_frame import features,NAMES
from . import spherical_frame as sphere
from . import expand_frame as growth
from .authority import issue,current

@dataclass(frozen=True)
class Reserve:
    base:object
    radial:tuple
    energy:float
    def digest(self):return sha256(json.dumps(dict(base=self.base.digest(),radial=self.radial,energy=self.energy),sort_keys=True,separators=(',',':')).encode()).hexdigest()
@dataclass(frozen=True)
class ExpandedReserve:
    initial:object
    grown:tuple
    bound:float
    witnesses:tuple
    def digest(self):return sha256(json.dumps(dict(initial=self.initial.digest(),grown=[vars(g)for g in self.grown],bound=self.bound,witness=self.witnesses),sort_keys=True,separators=(',',':')).encode()).hexdigest()

def fit(source,visible,seed):
    base=sphere.fit(source,visible,seed);E=np.concatenate([np.asarray(b.embedding)for b in base.frame.blocks]+[np.asarray(base.radii).T],axis=1)
    u=np.random.default_rng(seed+781).normal(size=64);u-=E@(E.T@u);u/=np.linalg.norm(u)
    require(np.max(abs(E.T@u))<1e-10,'orthogonal reserve radius')
    return issue(Reserve(base,tuple(map(float,u)),.20))

def initial_encode(source,initial,visible):
    require(current(initial,source,initial.base.frame.source_pin),'current issued initial reserve')
    F=dict(zip(NAMES,features(source,visible),strict=True))
    for b in initial.base.frame.blocks:
        if np.linalg.norm(growth.residual(b,F[b.name]))>1e-10:return 'unsupported_residual',None
    status,z,_,_=sphere.encode(source,initial.base,visible)
    if z is None:return status,None
    return 'encoded',math.sqrt(1-initial.energy)*z+math.sqrt(initial.energy)*np.asarray(initial.radial)

def acquire(source,initial,queries,seed):
    require(current(initial,source,initial.base.frame.source_pin),'current issued initial reserve')
    e=growth.acquire(source,initial.base,queries,seed);old=initial.base.frame
    E=np.concatenate([np.asarray(b.embedding)for b in old.blocks]+[np.asarray(initial.base.radii).T,np.asarray(initial.radial)[:,None]],axis=1)
    total=sum(len(g.basis[0])for g in e.grown);require(total>0 and E.shape[1]+total<=64,'reserved physical expansion budget')
    A=np.random.default_rng(seed+203).normal(size=(64,total));A-=E@(E.T@A);Q=np.linalg.qr(A)[0];require(np.max(abs(E.T@Q))<1e-10,'reserve orthogonal growth')
    G=[];off=0
    for g in e.grown:
        r=len(g.basis[0]);G.append(growth.Growth(g.name,g.basis,tuple(map(tuple,Q[:,off:off+r]))));off+=r
    lookup={b.name:b for b in old.blocks};norms=[]
    for visible,_ in e.independent_witnesses:
        F=dict(zip(NAMES,features(source,visible),strict=True))
        z=np.concatenate([np.asarray(g.basis).T@growth.residual(lookup[g.name],F[g.name])for g in G]);norms.append(float(np.linalg.norm(z)))
    bound=max(norms)*1.05;require(bound>1e-10,'new observed residual support')
    return issue(ExpandedReserve(initial,tuple(G),bound,e.independent_witnesses))

def encode(source,expanded,visible):
    initial=expanded.initial;frame=initial.base.frame
    require(current(expanded,source,frame.source_pin)and current(initial,source,frame.source_pin),'current issued expanded source reserve')
    F=dict(zip(NAMES,features(source,visible),strict=True));r={b.name:growth.residual(b,F[b.name])for b in frame.blocks}
    if all(np.linalg.norm(v)<1e-10 for v in r.values()):return initial_encode(source,initial,visible)
    status,z,_,_=sphere.encode(source,initial.base,visible)
    if z is None:return status,None
    G={g.name:g for g in expanded.grown};res=np.zeros(64);energy=0.
    for name,v in r.items():
        if np.linalg.norm(v)<1e-10:continue
        g=G.get(name)
        if g is None:return 'unsupported_residual',None
        D=np.asarray(g.basis);Q=np.asarray(g.embedding);c=D.T@v
        if np.linalg.norm(v-D@c)>=1e-9:return 'unsupported_residual',None
        a=c/expanded.bound;res+=Q@a;energy+=float(a@a)
    if energy>1+1e-10:return 'unsupported_reserve_radius',None
    out=math.sqrt(1-initial.energy)*z+math.sqrt(initial.energy)*(res+np.asarray(initial.radial)*math.sqrt(max(0.,1-energy)))
    require(abs(np.linalg.norm(out)-1)<1e-9,'bounded unit reserve energy')
    return 'encoded',out

def inverse(source,expanded,vector):
    x=np.asarray(vector,float);initial=expanded.initial;pin=initial.base.frame.source_pin
    require(current(expanded,source,pin) and current(initial,source,pin),'current issued expanded source reserve')
    require(x.shape==(64,) and np.isfinite(x).all() and abs(np.linalg.norm(x)-1)<1e-8,'unit finite reserve vector')
    e=initial.energy;k=len(initial.base.frame.blocks);G={g.name:g for g in expanded.grown};out={}
    # Unit norm alone does not prove a vector belongs to the reserved manifold.
    # Reject off-carrier energy, negative radial signs and energy transfer
    # between the fixed old spheres and the separate reserve.
    E=np.concatenate([np.asarray(b.embedding) for b in initial.base.frame.blocks]
        +[np.asarray(initial.base.radii).T,np.asarray(initial.radial)[:,None]]
        +[np.asarray(g.embedding) for g in expanded.grown],axis=1)
    require(np.max(abs(E@(E.T@x)-x))<1e-8,'vector not in witnessed reserve carrier')
    radial=float(np.asarray(initial.radial)@x)
    reserve_energy=radial*radial+sum(float(np.linalg.norm(np.asarray(g.embedding).T@x)**2) for g in expanded.grown)
    require(radial>=-1e-9 and abs(reserve_energy-e)<1e-8,'invalid reserve energy')
    for i,b in enumerate(initial.base.frame.blocks):
        r=float(np.asarray(initial.base.radii[i])@x)
        energy=float(np.linalg.norm(np.asarray(b.embedding).T@x)**2)+r*r
        require(r>=-1e-9 and abs(energy-(1-e)/k)<1e-8,'invalid old block sphere')
        base=(np.asarray(b.embedding).T@x)*math.sqrt(k/(1-e))*initial.base.bounds[i]
        val=np.asarray(b.basis)@base+np.asarray(b.mean)
        if b.name in G:
            g=G[b.name];d=(np.asarray(g.embedding).T@x)*expanded.bound/math.sqrt(e);val+=np.asarray(g.basis)@d
        out[b.name]=val
    return out

def audit(seed,source,visible,queries):
    initial=fit(source,visible,seed);expanded=acquire(source,initial,queries,seed);old_exact=0;novel_encoded=0;maxerr=0.;refused=[];raw_drift=[];fixed_anchor=[];k=len(initial.base.frame.blocks)
    for v in visible:
        s,a=initial_encode(source,initial,v);s2,b=encode(source,expanded,v);old_exact+=int(s==s2=='encoded'and np.array_equal(a,b))
    for v,_ in expanded.witnesses:
        s,z=encode(source,expanded,v)
        if z is None:refused.append((v,s));continue
        novel_encoded+=1;F=dict(zip(NAMES,features(source,v),strict=True));back=inverse(source,expanded,z)
        maxerr=max(maxerr,max(float(np.max(abs(back[n]-F[n])))for n in back))
        block=next(b for b in initial.base.frame.blocks if b.name=='identity');E=np.asarray(block.embedding)
        full=np.asarray(z);q0=E.T@full
        # Compare identity across context with same visible pair, including
        # appended direction. No projection onto the native q is involved.
        changed=(v[0],v[1],(v[2]+1)%3);s2,z2=encode(source,expanded,changed)
        if z2 is not None:fixed_anchor.append(float(np.max(abs(q0-E.T@z2))))
        # Strong dense renormalization comparator: if one adds the exact
        # residual to a full-unit old sphere, existing identity is rescaled.
        _,old_z,_,_=sphere.encode(source,initial.base,v)
        R=np.zeros(64)
        for g in expanded.grown:
            b=next(b for b in initial.base.frame.blocks if b.name==g.name)
            R+=np.asarray(g.embedding)@(np.asarray(g.basis).T@growth.residual(b,F[b.name])/expanded.bound)
        dense=(old_z+R)/np.linalg.norm(old_z+R);raw_drift.append(float(np.linalg.norm(E.T@dense-E.T@old_z)))
    return dict(seed=seed,initial=initial.digest(),expanded=expanded.digest(),reserve_energy=initial.energy,initial_rank=sum(b.rank for b in initial.base.frame.blocks)+len(initial.base.radii)+1,appended_rank=sum(len(g.basis[0])for g in expanded.grown),old_exact=old_exact,old_total=len(visible),independently_witnessed_novel=len(expanded.witnesses),novel_encoded=novel_encoded,refused=refused,full_feature_inverse_max=maxerr,identity_context_max=max(fixed_anchor)if fixed_anchor else None,dense_renormalization_identity_drift_median=float(np.median(raw_drift))if raw_drift else None,native_ticks=0)

if __name__=='__main__':
    import argparse
    from pathlib import Path
    from .fixture import design,source_fixture
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (11303,11311):
        r,s,b,p=design(seed);owner,C,H,Q=source_fixture(seed+17000);require(owner.digest()==s.owner.digest(),'exact canonical source snapshot replay')
        v=tuple(tuple(x['visible'])for x in r if x['split']=='train');rows.append(audit(seed,s,v,tuple(c[0]for c in C)));a.out.write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
