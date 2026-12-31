"""Wave21B: source-reference locality across actual canonical HKB revisions.

A live cross-context average is an implicit coupling. Freeze the reference
learned at M0 while updating the independently qualified new context relation.
No native W change, no fabricated observed role or answer, no new model training
beyond source counts. Detached 64D carrier and source authority audit.
"""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
import numpy as np
from .fixture import design,source_fixture,Source
from .factor_frame import features,NAMES,SIMPLEX
from . import spherical_frame as sphere
from .authority import issue,issued,current
from ..global_merge.experience_core import ExperienceCore
from ..hkb.bound_world import paired
from ..blue_wave17_hypergraph.hypergraph import observations
from ..blue_wave17_hypergraph.benchmark import FACETS
from ..blue_wave18_context_charts.charts import fit
from ..blue_wave18_ca3_source_gate.gate import require

ALL=tuple((x,y,c)for c in range(3)for x in range(3)for y in range(3))

def revise_context(owner,context,facet):
    before=owner.digest();_,body=owner.views();packets=[];n=0
    for _,r in (v for v in body._active.values() if v[1].context==context):
        a=dict(r.after);lab=a[facet].index(1.0);a[facet]=tuple(float(j==(lab+1)%3)for j in range(3))
        packets.append(paired(r.event,r.group,r.partition,r.left,r.predicate,r.right,dict(r.before),a,place=(r.scope,r.context,r.time),revision=r.revision+1));n+=1
    require(n>0 and n%2==0,'actual paired source revisions')
    for i in range(0,n,256):owner.revise(tuple(packets[i:i+256]),expected_digest=owner.digest())
    require(owner.digest()!=before,'new canonical M owner')
    return n

def frame_arrays(initial,vals):
    current=[];out=np.zeros(64);k=len(initial.frame.blocks)
    for i,b in enumerate(initial.frame.blocks):
        v=np.asarray(vals[b.name]);basis=np.asarray(b.basis);E=np.asarray(b.embedding);u=np.asarray(initial.radii[i]);z=(v-np.asarray(b.mean))@basis/initial.bounds[i]
        if np.linalg.norm(v-np.asarray(b.mean)-basis@(basis.T@(v-np.asarray(b.mean))))>1e-8:return 'unsupported_rank',None
        n=float(np.linalg.norm(z))
        if n>1+1e-10:return 'unsupported_radius',None
        carrier=(E@z+u*math.sqrt(max(0.,1-n*n)))/math.sqrt(k);out+=carrier;current.append((b.name,carrier))
    require(abs(np.linalg.norm(out)-1)<1e-8,'unit carrier')
    return 'encoded',out

def fixed_features(source,visible,reference):
    vals=dict(zip(NAMES,features(source,visible),strict=True));p=np.asarray(source.posterior(visible));vals['source_context_delta']=(p-reference[visible[:2]])@SIMPLEX
    return vals

def audit(seed):
    _,old,_,prov=design(seed);M0,C,U0,H=source_fixture(seed+17000);require(M0.digest()==old.owner.digest(),'canonical M0 replica')
    # Old frame is qualified only against M0; use its actual detached coordinate
    # arrays as a frozen calibration artifact, not as a current source oracle.
    geometry=sphere.fit(old,ALL,seed);reference={(x,y):np.mean([old.posterior((x,y,c))for c in range(3)],axis=0)for x in range(3)for y in range(3)}
    baseline={};original={};p0={}
    for key in ALL:
        p0[key]=np.asarray(old.posterior(key));original[key]=dict(zip(NAMES,features(old,key),strict=True));a,z,_,_=sphere.encode(old,geometry,key);require(a=='encoded','old source frame');baseline[key]=z
        s,q=frame_arrays(geometry,fixed_features(old,key,reference));require(s=='encoded' and np.array_equal(q,z),'frozen reference reproduces initial frame bytes')
    M1=ExperienceCore.restore(M0.snapshot());U1=ExperienceCore.restore(U0.snapshot());context=old.locations[0][1];facet=old.axes[2]
    n=revise_context(M1,context,facet);m=revise_context(U1,context,facet)
    require(not old.model.current(M1),'old source authority refuses new owner')
    models,a=fit(M1,C,FACETS);model=models['local_shared_theta'];require(model.topology==old.model.topology,'fixed shared topology after factual revision')
    new=Source(M1,model,old.axes,model.locations)
    # Independent held source truth, not a teacher of the revised model.
    truths={};held_count=0;guards=[]
    for c,Q in enumerate(H):
        rr=observations(U1,Q,FACETS,'validate');held_count+=len(rr)
        for r in rr:
            x,y,z=(r.labels[FACETS.index(v)]for v in old.axes);k=(x,y,c);require(k not in truths or truths[k]==z,'independent revised truth consistency');truths[k]=z
        gg=observations(M1,C[c][2],FACETS,'validate');correct=sum(int(np.argmax(new.posterior(tuple(r.labels[FACETS.index(v)]for v in old.axes[:2])+(c,))))==r.labels[FACETS.index(facet)]for r in gg)
        require(correct==len(gg) and a['local_shared_theta'][c]['gain_lower']>0,'independent revised GUARD');guards.append(correct)
    require(len(truths)==27,'held complete coverage')
    rows=[]
    for key in ALL:
        p1=np.asarray(new.posterior(key));require(int(p1.argmax())==truths[key],'revised observed source prediction')
        f1=dict(zip(NAMES,features(new,key),strict=True));f2=fixed_features(new,key,reference);s,z=frame_arrays(geometry,f1);t,w=frame_arrays(geometry,f2)
        rows.append(dict(visible=key,affected=key[2]==0,old_class=int(p0[key].argmax()),new_class=int(p1.argmax()),source_posterior_equal=bool(np.array_equal(p0[key],p1)),live_delta_drift=float(np.linalg.norm(f1['source_context_delta']-original[key]['source_context_delta'])),fixed_delta_drift=float(np.linalg.norm(f2['source_context_delta']-original[key]['source_context_delta'])),live_status=s,fixed_status=t,live_byte_exact=bool(z is not None and np.array_equal(z,baseline[key])),fixed_byte_exact=bool(w is not None and np.array_equal(w,baseline[key])),live_l2=None if z is None else float(np.linalg.norm(z-baseline[key])),fixed_l2=None if w is None else float(np.linalg.norm(w-baseline[key]))))
    protected=[r for r in rows if not r['affected']];changed=[r for r in rows if r['affected']]
    return dict(seed=seed,M0=M0.digest(),M1=M1.digest(),old_source=prov['source_pin'],new_source=model.source_pin,source_packets_revised=n,held_packets_revised=m,held_observations=held_count,guard=guards,theta_same=True,source_old_authority_refused=True,protected_posterior_equal=sum(r['source_posterior_equal']for r in protected),protected_live_exact=sum(r['live_byte_exact']for r in protected),protected_fixed_exact=sum(r['fixed_byte_exact']for r in protected),affected_changed_class=sum(r['old_class']!=r['new_class']for r in changed),affected_fixed_encoded=sum(r['fixed_status']=='encoded'for r in changed),affected_live_encoded=sum(r['live_status']=='encoded'for r in changed),rows=rows,native_ticks=0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[11303,11311]);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in a.seeds:
        try:rows.append(audit(seed))
        except Exception as e:rows.append(dict(seed=seed,error=type(e).__name__+': '+str(e),native_ticks=0))
        a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print({k:v for k,v in rows[-1].items()if k!='rows'},flush=True)
