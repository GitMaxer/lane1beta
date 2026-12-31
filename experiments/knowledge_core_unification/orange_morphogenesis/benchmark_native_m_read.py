"""Causal M A/B/A and actual isolated physical D1-D7/spikes/MESH.
Controlled two-world source-qualified ExperienceCore; not language generation."""
import argparse,json
from pathlib import Path
import numpy as np
from ..hkb.bound_world import HOME,ROLES,PATHS,calibration,paired,read_packet,report
from ..hkb.body import KnowledgeBody
from ..global_merge.experience_core import ExperienceCore,Experience
from ..hkb.trajectory import freeze
from ..hkb.superposition import Memory
from .test_experience_owner import fixture
from .native_m_read import latent,drive,physiology

RECEIVERS=(18151,18169,18181)
AMPLITUDES=(6.,12.,24.,48.)


def source_world(seed,width,extra_views=0):
    _,parts,s,state=fixture(seed)
    b=KnowledgeBody("physical-M",[f"sample-{i}" for i in range(160)]+["sensor","held","protected"],
                    {"sense":ROLES})
    c=ExperienceCore(b,"physical-M-geometry",scope=HOME[0])
    rows=tuple(tuple(Experience(e.packet,e.sensor,e.view64) for e in part) for part in parts)
    assert c.acquire(HOME[1],"sensor",*rows,expected_digest=c.digest())["geometry_changed"]
    other={17:(.5,.5,0.),27:(0.,.5,.5)}
    c.revise(tuple(report("held-obs",g,"held",state) for g in ("r","b"))+
             tuple(report("protected-obs",g,"protected",other) for g in ("r","b")),
             expected_digest=c.digest())
    cal,_,_=calibration(seed);p=freeze(cal,HOME,("a","b"));path=PATHS[0]
    view=s.samples(0,1)[0].point;q=read_packet("held");pq=read_packet("protected")
    saved=c.snapshot()
    def read(owner,packet):
        f=owner.read(packet,view,p,path,width=width,seed=seed)
        # Reconstruct the same independent HKB M as the private owner, with
        # exact generation match. No mutation of owner or frozen law.
        _,b=owner.views();m=Memory.acquire(b,("sense",),width=width,seed=seed)
        assert f.memory==m.generation
        return latent(m,p,packet,path,f),f.status
    (a,flat),status=read(c,q);assert status=="inferred"
    (pa,_),status=read(c,pq);assert status=="inferred"
    new={8:(0.,0.,1.),9:(1.,0.,0.)}
    c.revise((report("held-obs","r","held",new,1),),expected_digest=c.digest())
    (blocked,_),status=read(c,q);assert status=="disputed_field" and not np.any(blocked)
    c.revise((report("held-obs","b","held",new,1),),expected_digest=c.digest())
    (b,flat_b),status=read(c,q);assert status=="inferred" and not np.allclose(a,b)
    saved_b=c.snapshot()
    (pb,_),status=read(c,pq);assert status=="inferred"
    (frozen,_),status=read(ExperienceCore.restore(saved),q);assert status=="inferred"
    c.revise(tuple(report("held-obs",g,"held",state,2) for g in ("r","b")),
             expected_digest=c.digest())
    (restored,_),status=read(c,q);assert status=="inferred"
    assert np.allclose(a,frozen,atol=1e-10) and np.allclose(a,restored,atol=1e-10)
    assert np.allclose(pa,pb,atol=1e-10)
    base=(view,dict(A=a,B=b,frozen=frozen,restored=restored,blocked=blocked,
        cue_only=np.zeros(width),protected_A=pa,protected_B=pb,flat_A=flat,flat_B=flat_b),p.digest)
    if not extra_views:return base
    old,new_owner=ExperienceCore.restore(saved),ExperienceCore.restore(saved_b)
    variants=[];rejected=0
    for observed in s.samples(0,extra_views):
        view=observed.point
        (va,_),sa=read(old,q)
        (vb,_),sb=read(new_owner,q)
        if sa=="inferred" and sb=="inferred":
            assert np.allclose(va,a,atol=1e-10) and np.allclose(vb,b,atol=1e-10)
            variants.append((view,va,vb))
        else:rejected+=1
    return (*base,variants,rejected)


def diff(a,b):
    return {k:dict(equal=bool(np.array_equal(a[k],b[k])),
                   max_diff=float(np.max(np.abs(a[k]-b[k]))),
                   changed=int(np.count_nonzero(a[k]!=b[k]))) for k in ("dendrite","spikes","mesh","atp")}


def panel(view,latents,theta,seed,width,source_seed,amplitude,centered):
    drives={k:drive(view,v) for k,v in latents.items()}
    result={k:physiology(c,x,seed,amplitude,centered=centered) for k,(c,x) in drives.items()}
    a=result["A"]
    assert all(v["weight_pins"]==a["weight_pins"] and v["initial_pins"]==a["initial_pins"] for v in result.values())
    pairs={name:diff(result[x],result[y]) for name,(x,y) in {
        "A_vs_B":("A","B"),"A_vs_frozen":("A","frozen"),"A_vs_restored":("A","restored"),
        "protected":("protected_A","protected_B"),"blocked":("blocked","cue_only"),
        "flat_A":("A","flat_A"),"flat_B":("B","flat_B")}.items()}
    assert all(pairs["A_vs_frozen"][k]["equal"] and pairs["blocked"][k]["equal"] for k in ("dendrite","spikes","mesh","atp"))
    # Count actual spikes per zone; mesh is driven by spikes exclusively.
    counts={k:[int(x) for x in r["spikes"].sum(axis=(0,2,3))] for k,r in result.items()}
    zone_change=[int(np.count_nonzero(result["A"]["spikes"][:,i]!=result["B"]["spikes"][:,i])) for i in range(2)]
    assert zone_change[0]==0, "fixed sensory cue zone changed"
    return dict(receiver_seed=seed,source_seed=source_seed,width=width,amplitude=amplitude,
                centered=centered,theta=theta,pairs=pairs,zone_spike_counts=counts,zone_A_vs_B_changed=zone_change,
                weight_pins=a["weight_pins"],initial_pins=a["initial_pins"],ticks=a["ticks"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--amplitudes",nargs="+",type=float,default=AMPLITUDES)
    cli.add_argument("--centered",action="store_true");a=cli.parse_args()
    import torch
    torch.set_num_threads(1)
    panels=[]
    for source_seed,width in ((2046,256),(2048,512)):
        view,latents,theta=source_world(source_seed,width)
        for receiver in RECEIVERS:
            for amp in a.amplitudes:
                r=panel(view,latents,theta,receiver,width,source_seed,amp,a.centered)
                panels.append(r)
                print(source_seed,width,receiver,amp,r["zone_spike_counts"]["A"],
                      r["zone_spike_counts"]["B"],r["pairs"]["A_vs_B"]["spikes"]["changed"],
                      r["pairs"]["A_vs_B"]["mesh"]["changed"],flush=True)
    a.out.write_text(json.dumps(dict(scope="isolated_native_dendrite_neuron_spike_only_mesh_no_decoder",
                         panels=panels),indent=2,sort_keys=True)+"\n")
