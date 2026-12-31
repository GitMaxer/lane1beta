"""Wave20A: same-novelty signed residual control on actual HKB sources.

The 2x2 square is withheld from the frame, not from canonical HKB. No
answer labels or native weights are used. Compare exact feature recovery
under equal reserve radius and angular dose; not semantic/physical proof.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from .fixture import design,source_fixture
from .factor_frame import features,NAMES
from .expand_frame import residual
from . import reserved_frame as reserve,spherical_frame as sphere
from ..blue_wave18_ca3_source_gate.gate import require

FIT=tuple((x,y,c) for c in range(3) for x in range(3) for y in range(3) if x==2 or y==2)
HELD=tuple((x,y,c) for c in range(3) for x in range(2) for y in range(2))

def squared_audit(seed):
    _,source,_,prov=design(seed)
    owner,C,held,H=source_fixture(seed+17000)
    require(owner.digest()==source.owner.digest(),'canonical repeated owner')
    initial=reserve.fit(source,FIT,seed)
    expanded=reserve.acquire(source,initial,tuple(c[0] for c in C),seed)
    require(set(v for v,_ in expanded.witnesses)==set(HELD),'independent witnesses for all square cells')
    require(len(expanded.grown)==1 and expanded.grown[0].name=='identity_marker' and len(expanded.grown[0].basis[0])==1,'one novel typed interaction direction')
    g=expanded.grown[0];axis=np.asarray(g.embedding)[:,0];D=np.asarray(g.basis)[:,0];rad=np.asarray(initial.radial)
    block=next(b for b in initial.base.frame.blocks if b.name==g.name)
    old_parity=0;rows=[];vectors=[]
    for key in FIT:
        s,a=reserve.initial_encode(source,initial,key);t,b=reserve.encode(source,expanded,key)
        require(s==t=='encoded','old frame available');old_parity+=int(np.array_equal(a,b))
    for key in HELD:
        s,z=reserve.initial_encode(source,initial,key);require(s=='unsupported_residual' and z is None,'unseen residual initially refused')
        s,z=reserve.encode(source,expanded,key);require(s=='encoded','qualified expanded carrier')
        _,p,_,_=sphere.encode(source,initial.base,key);p=math.sqrt(1-initial.energy)*p+math.sqrt(initial.energy)*rad
        real=float(axis@z);coeff=float(D@residual(block,dict(zip(NAMES,features(source,key),strict=True))[g.name]))
        # Matched energy + identical non-reserve coordinates. All controls
        # leave old vectors unchanged. The sign swap preserves Gram exactly.
        const=z-axis*real+axis*abs(real);flip=z-2*axis*real
        vectors.append([z,p,const,flip])
        target=dict(zip(NAMES,features(source,key),strict=True))
        observed={}
        for name,v in zip(('exact','projected','novelty_constant','sign_swapped'),vectors[-1]):
            back=reserve.inverse(source,expanded,v);err=max(float(np.max(abs(back[n]-target[n]))) for n in back)
            observed[name]=dict(max_feature_error=err,interaction_error=float(np.linalg.norm(back[g.name]-target[g.name])),unit_norm=float(np.linalg.norm(v)),delta_from_projected=float(np.linalg.norm(v-p)),radial=float(rad@v),reserve_signal=float(axis@v))
        rows.append(dict(visible=key,coefficient=coeff,source_class=int(np.argmax(source.posterior(key))),witnesses=len(dict(expanded.witnesses)[key]),controls=observed))
    V=np.asarray(vectors);require(old_parity==len(FIT),'old bit parity')
    require(len([r for r in rows if r['coefficient']>0])==6 and len([r for r in rows if r['coefficient']<0])==6,'balanced true residual signs')
    require(max(abs(abs(r['coefficient'])-.5) for r in rows)<1e-10,'equal novelty magnitude')
    exact,proj,const,flip=(V[:,i,:] for i in range(4))
    require(np.max(abs(exact@exact.T-flip@flip.T))<1e-9,'sign reversal Gram sham')
    for r in rows:
        d=r['controls'];require(max(abs(d[k]['delta_from_projected']-d['exact']['delta_from_projected']) for k in ('novelty_constant','sign_swapped'))<1e-9,'matched angular dose')
    accuracy={name:sum(r['controls'][name]['max_feature_error']<1e-8 for r in rows) for name in rows[0]['controls']}
    return dict(seed=seed,source_pin=prov['source_pin'],held_owner=held.digest(),initial=initial.digest(),expanded=expanded.digest(),old_exact=old_parity,old_total=len(FIT),new_total=len(HELD),initial_refused=len(HELD),restored=accuracy,active_dims_before=sum(b.rank for b in initial.base.frame.blocks)+len(initial.base.radii)+1,active_dims_after=sum(b.rank for b in initial.base.frame.blocks)+len(initial.base.radii)+2,gram_sign_sham_error=float(np.max(abs(exact@exact.T-flip@flip.T))),rows=rows,native_ticks=0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[11303,11311]);a=p.parse_args();out=[]
    for seed in a.seeds:
        try:out.append(squared_audit(seed))
        except Exception as e:out.append(dict(seed=seed,error=type(e).__name__+': '+str(e),native_ticks=0))
        a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print({k:v for k,v in out[-1].items() if k!='rows'},flush=True)
