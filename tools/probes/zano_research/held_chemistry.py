"""Detached W2/W13 exact held-operator references and native falsification.

Mathematical exactness in the stated held-input ODE, not universal bitwise
or native equivalence. No live chemistry, receptor, clock or graph writes.
"""
import hashlib
import math
from pathlib import Path

MAX_NODES=256
MAX_EDGES=4096
MAX_SUBSTEPS=64
NATIVE_SOURCE={
    "volume":"e5085d914e96b2580c48f45f868049066e65539be948b9d5700d1721cad27d67",
    "receptor_kinetics":"c2de394b3d26038f879c53246dc72e852522f5255ce417e2afa8bdda57789097",
    "agents":"257d6e8737852e3afd0134f6f43b2f4cdaeb15afcd594029f7bb92817d0b3c40",
}


def _real(x):
    if type(x) not in (int,float):
        raise ValueError("finite real scalar required")
    try:v=float(x)
    except OverflowError as exc:raise ValueError("unrepresentable scalar") from exc
    if not math.isfinite(v):
        raise ValueError("finite real scalar required")
    return v


def held_availability(available,occupied,desensitize,recover,dt):
    """Solve da/dt = recover*(1-a) - desensitize*occupied*a.

    Occupancy is held independently; this is not the exact coupled
    binding-plus-desensitization system when occupancy itself evolves.
    """
    a,o,d,r,t=map(_real,(available,occupied,desensitize,recover,dt))
    if not 0<=a<=1 or not 0<=o<=1 or min(d,r,t)<0:
        raise ValueError("held availability domain")
    rate=r+d*o
    if not math.isfinite(rate):
        raise ValueError("unrepresentable held rate")
    if t==0 or rate==0:
        return a
    alpha=-math.expm1(-rate*t)
    result=(1-alpha)*a+alpha*(r/rate)
    if not math.isfinite(result) or not 0<=result<=1:
        raise ValueError("unrepresentable held availability")
    return result


def _graph(field,edges,dt):
    if type(field) is not tuple or not 1<=len(field)<=MAX_NODES:
        raise ValueError("bounded immutable field")
    if type(edges) is not tuple or len(edges)>MAX_EDGES:
        raise ValueError("bounded immutable graph")
    a=tuple(map(_real,field));t=_real(dt);n=len(a)
    if min(a)<0 or t<0:
        raise ValueError("nonnegative field and time required")
    canonical=[];seen=set()
    for e in edges:
        if type(e) is not tuple or len(e)!=3:
            raise ValueError("edge geometry")
        i,j,r=e
        if type(i) is not int or type(j) is not int or not 0<=i<n or not 0<=j<n or i==j:
            raise ValueError("edge address")
        i,j=sorted((i,j));r=_real(r)
        if r<0 or (i,j) in seen:
            raise ValueError("duplicate or negative edge")
        seen.add((i,j))
        if r:canonical.append((i,j,r))
    return a,tuple(sorted(canonical)),t


def _pair(x,i,j,r,t):
    # Positive convex mixing; multiply r*t before the factor two.
    # expm1 preserves the small held-interval coefficient.
    if t==0:return
    alpha=-.5*math.expm1(-2*(r*t))
    u,v=x[i],x[j]
    x[i],x[j]=(1-alpha)*u+alpha*v,alpha*u+(1-alpha)*v
    if not math.isfinite(x[i]) or not math.isfinite(x[j]):
        raise ValueError("represented field overflow")


def disjoint_diffusion(field,edges,dt):
    """Exact real-arithmetic equal-volume graph diffusion only on disjoint edges.

    Nonoverlapping positive-rate pair generators commute; overlapping
    support is rejected, not silently approximated. Zero-rate edges are
    inert, duplicate physical coordinates still rejected.
    """
    a,es,t=_graph(field,edges,dt)
    used=set()
    for i,j,r in es:
        if i in used or j in used:
            raise ValueError("positive edges do not form disjoint support")
        used.update((i,j))
    x=list(a)
    for i,j,r in es:_pair(x,i,j,r,t)
    return tuple(x)


def strang_diagnostic(field,edges,dt,*,substeps=1):
    """Canonical symmetric approximate splitting on overlapping graphs.

    Explicit diagnostic only. This is not a generally exact exponential,
    nor permission to split a live physical tick.
    """
    a,es,t=_graph(field,edges,dt)
    if type(substeps) is not int or not 1<=substeps<=MAX_SUBSTEPS:
        raise ValueError("bounded diagnostic substeps")
    # Deterministic greedy disjoint coloring, preserve exact pair order
    # inside each group. All edges share one explicit physical interval.
    groups=[];occupied=[]
    for i,j,r in es:
        for g,used in zip(groups,occupied):
            if i not in used and j not in used:
                g.append((i,j,r));used.update((i,j));break
        else:
            groups.append([(i,j,r)]);occupied.append({i,j})
    if not groups:return a
    schedule=[(g,.5) for g in groups[:-1]]+[(groups[-1],1.)]+[(g,.5) for g in reversed(groups[:-1])]
    x=list(a)
    for _ in range(substeps):
        for g,f in schedule:
            for i,j,r in g:_pair(x,i,j,r,t/substeps*f)
    return tuple(x)


def _source_guard():
    from ziwago.chemistry import volume,receptor_kinetics,agents
    for module in (volume,receptor_kinetics,agents):
        key=module.__name__.rsplit(".",1)[-1]
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()!=NATIVE_SOURCE[key]:
            raise ValueError("native chemistry source requires requalification: "+key)


def _matrix(field,edges,dt):
    import torch
    a=torch.tensor(field,dtype=torch.float64)
    l=torch.zeros(len(field),len(field),dtype=torch.float64)
    for i,j,r in edges:
        l[i,i]-=r;l[j,j]-=r;l[i,j]+=r;l[j,i]+=r
    return (torch.matrix_exp(l*dt)@a).tolist()


def _native_controls():
    import torch
    from ziwago.chemistry.volume import VolumeTransmission
    from ziwago.chemistry.receptor_kinetics import occupancy
    n=9
    v=VolumeTransmission(n,radius=2,no_tau=1000.)
    v.no[4]=1.
    before=v.no.clone()
    zero=torch.zeros(n)
    v.step(zero,zero,dt_ms=1.)
    expected=before*math.exp(-1./1000.)
    assert torch.equal(v.no.view(torch.int32),expected.view(torch.int32))
    # Existing field decays locally; graph diffusion would redistribute.
    pair=disjoint_diffusion(tuple(map(float,before)),((4,5,.33),),1.)
    assert float(v.no[5])==0. and pair[5]>0.
    # Native spatial source convolution uses zero-padding. A pulse near
    # a boundary loses source mass vs center; no conserved equal-volume
    # graph operator can reproduce that as a pure redistribution.
    source_masses=[]
    for i in (0,4):
        owner=VolumeTransmission(n,radius=2,no_tau=1000.)
        ca=torch.zeros(n);ca[i]=1.
        owner.step(ca,zero,dt_ms=1.)
        source_masses.append(float(owner.no.sum()))
    assert 0<source_masses[0]<source_masses[1]
    # Native H2S occupancy is algebraic on the actual volume concentration,
    # not a stored availability clock. Read actual successive held inputs.
    body=VolumeTransmission(4,radius=0)
    availability=1.;samples=[]
    for spikes in (torch.ones(4),torch.zeros(4),torch.ones(4),torch.zeros(4)):
        body.step(torch.zeros(4),spikes,dt_ms=100.)
        observed=body.cortical_h2s_occupancies(2,2)
        direct=(body.h2s/(1+body.h2s)).reshape(2,2).mean(1).tolist()
        assert tuple(direct)==observed
        availability=held_availability(availability,observed[0],.02,.005,100.)
        samples.append({"native_h2s":float(body.h2s[0]),"native_algebraic_occupancy":observed[0],
                        "hypothetical_held_availability":availability})
    # The existing scalar binding ODE pure reference actually evolves with
    # time; it cannot be identified with the algebraic native actuator.
    bound=occupancy(0.,1.,1.,1.,.1)
    return {"native_no_initial_mass":float(before.sum()),"native_no_after_mass":float(v.no.sum()),
            "native_neighbor":float(v.no[5]),"graph_neighbor":pair[5],
            "native_source_mass_edge_center":source_masses,"actual_volume_h2s":samples,
            "pure_binding_after_short_interval":bound,
            "algebraic_concentration_one":.5}


def audit():
    _source_guard()
    from random import Random
    r=Random(71);max_error=0.;max_mass=0.
    for _ in range(120):
        n=8;a=tuple(r.random()*2 for _ in range(n))
        edges=tuple((j,j+1,r.random()) for j in range(0,n,2));dt=r.random()*2
        got=disjoint_diffusion(a,edges,dt)
        exact=_matrix(a,edges,dt)
        max_error=max(max_error,max(abs(x-y) for x,y in zip(got,exact)))
        max_mass=max(max_mass,abs(math.fsum(got)-math.fsum(a)))
    a=(1.,0.,0.);edges=((0,1,1.),(1,2,1.))
    exact=_matrix(a,edges,1.)
    forward=list(a);reverse=list(a)
    for i,j,r in edges:_pair(forward,i,j,r,1.)
    for i,j,r in reversed(edges):_pair(reverse,i,j,r,1.)
    errors=[]
    for sub in (1,2,4,8,16,32):
        result=strang_diagnostic(a,edges,1.,substeps=sub)
        errors.append(math.sqrt(math.fsum((x-y)**2 for x,y in zip(result,exact))))
    # Same average occupancy, different ordering because recovery adds an
    # affine term: changing occupancy is not a held-input semigroup.
    initial=.4;d=2.;recovery=.3;dt=1.
    a01=held_availability(held_availability(initial,0.,d,recovery,dt),1.,d,recovery,dt)
    a10=held_availability(held_availability(initial,1.,d,recovery,dt),0.,d,recovery,dt)
    collapsed=held_availability(initial,.5,d,recovery,2*dt)
    return {"native_source":NATIVE_SOURCE,"disjoint_trials":120,"disjoint_max_abs_error":max_error,
            "disjoint_max_mass_roundoff":max_mass,"overlapping_exact":exact,"overlapping_forward":forward,
            "overlapping_reverse":reverse,"strang_l2":errors,
            "availability_occupancy_order":{"held_0_then_1":a01,"held_1_then_0":a10,"average_held":collapsed},
            "native":_native_controls(),"scope":"mathematical and actual disposable native controls only"}


if __name__=="__main__":
    import json
    print(json.dumps(audit(),indent=2))
