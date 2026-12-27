"""Offline geometry of the existing cold native CA3 cleanup and memory cues.
All tensors/labels declared synthetic. No installer, runtime change or GPU.
"""
import importlib.util
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import torch
import torch.nn.functional as F

from tools.experiment_ca3_batch import fixture, native_serial, COORD
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cognition.language.ca3_batch import compile_append_candidate, TENSORS
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.cognition.language.role_alignment import fit_span_alignment, transport_event

R13=Path(__file__).with_name("round-13-memory-alignment.py")
spec=importlib.util.spec_from_file_location("role_r13",R13)
role=importlib.util.module_from_spec(spec);spec.loader.exec_module(role)
THRESHOLD=.12 # existing cold cleanup gate
SCALE=.30    # existing no-SDR score branch

def sha(owner): return data_sha256(export_runtime_tree(owner))
def unit(v): return F.normalize(v.double(),dim=0)

def cap_boundary(q, direction, level):
    """Nearest point of direction dot v = level on real-valued unit sphere."""
    n=direction.norm().item()
    if not n or abs(level)>n:return None
    h=direction/n
    c=max(-1.,min(1.,level/n))
    tangent=q-(q@h)*h
    if tangent.norm()<1e-12:
        basis=torch.zeros_like(q);basis[h.abs().argmin()]=1.
        tangent=basis-(basis@h)*h
    tangent=unit(tangent)
    return c*h+math.sqrt(max(0.,1-c*c))*tangent

def certificate(readout,q):
    """Exact real-arithmetic cold no-SDR unit-sphere decision distance.
    Returns closest point on an acceptance or winner boundary.
    No floating point/tie-policy certificate, no claim of semantic correctness.
    """
    u=unit(F.normalize(q.float(),dim=0))
    w=readout.w_ca3_attractors.double()
    # Read the actual native float32 salience multipliers before lifting.
    gates=(1+.15*torch.tanh(readout.w_ca3_salience-1)).double()
    a=SCALE*gates[:,None]*w
    scores=(a@u).clamp_min(0)
    top=int(scores.argmax())
    winner=top if scores[top].item()>=THRESHOLD else -1
    boundaries=[]
    def add(kind,row,n,level):
        b=cap_boundary(u,n,level)
        if b is not None:
            boundaries.append((float((b-u).norm()),kind,row,b))
    if winner<0:
        # Empty memory or caps not reachable are not in the fixture.
        for j in range(len(a)):add("acceptance",j,a[j],THRESHOLD)
    else:
        add("rejection",winner,a[winner],THRESHOLD)
        for j in range(len(a)):
            if j==winner:continue
            n=a[winner]-a[j]
            if n.norm()==0:
                boundaries.append((0.,"tie",j,u));continue
            add("tie",j,n,0.)
    dist,kind,row,point=min(boundaries,key=lambda v:v[0])
    return dict(winner=winner,scores=scores.tolist(),radius=dist,kind=kind,row=row,
                u=u,point=point)

def direction_at_fraction(u,b,fraction):
    """Walk along closest boundary geodesic; fractions >1 cross it."""
    c=float((u@b).clamp(-1,1))
    angle=math.acos(c)
    tangent=unit(b-c*u)
    return ((math.cos(angle*fraction)*u+math.sin(angle*fraction)*tangent).float())

def actual(readout,q,sdr=None):
    proxy=SimpleNamespace(**{name:getattr(readout,name) for name in TENSORS})
    _,poles=ReadoutMath.clean_up_stimulus_in_ca3_attractor(proxy,q,sdr)
    return dict(winner=proxy.last_top_pole_idx,raw_score=float(poles[0][0]) if poles else None)

def sphere_sweep(seed,count=8):
    base,episodes,novel=fixture(seed=seed,count=count)
    readout=native_serial(base,episodes)
    anchor=sha(readout)
    queries=[("retention",0,readout.w_ca3_attractors[0]+.01*novel),
             ("absent",-1,novel)]
    queries.extend(("acquisition",i+1,ep["cue"]+.01*novel) for i,ep in enumerate(episodes))
    # A competitor already wins an intended old label. Robustness and
    # knowledge correctness must be evaluated separately.
    queries.append(("competing_old",0,.6*readout.w_ca3_attractors[0]+.8*readout.w_ca3_attractors[1]))
    rows=[]
    for kind,expected,q in queries:
        c=certificate(readout,q)
        n=actual(readout,q)
        assert n["winner"]==c["winner"]
        if n["raw_score"] is not None:
            assert abs(n["raw_score"]-c["scores"][n["winner"]])<2e-7
        # Probe both sides of mathematically nearest decision boundary.
        probes=[]
        for fraction in (.50,.99,1.01,1.10):
            v=direction_at_fraction(c["u"],c["point"],fraction)
            dist=float((unit(F.normalize(v,dim=0))-c["u"]).norm())
            rec=actual(readout,v)
            probes.append(dict(fraction=fraction,dist=dist,**rec))
        assert all(r["winner"]==n["winner"] for r in probes[:2])
        assert all(r["winner"]!=n["winner"] for r in probes[2:])
        # Multiple random unit-sphere perturbation directions inside radius.
        gen=torch.Generator().manual_seed(seed*100+len(rows))
        for _ in range(12):
            x=torch.randn(64,generator=gen,dtype=torch.float64)
            tangent=unit(x-(x@c["u"])*c["u"])
            angle=2*math.asin(.8*c["radius"]/2)
            v=(math.cos(angle)*c["u"]+math.sin(angle)*tangent).float()
            assert actual(readout,v)["winner"]==n["winner"]
        assert sha(readout)==anchor
        rows.append(dict(kind=kind,expected=expected,correct=n["winner"]==expected,
                   actual=n,certificate={k:v for k,v in c.items() if k not in ("u","point")},
                   closest_boundary=c["point"].tolist(),probes=probes,random_inside=12,
                   owner_sha=anchor))
    return rows

def role_geometry(seed,n_eval=12):
    vocab,fit,ev=role.corpus(4,n_eval)
    alignment=fit_span_alignment(fit)
    with tempfile.TemporaryDirectory() as tmp:
        core=role.make_encoder(vocab,seed,tmp)
        sensory_sha=sha(core)
        memory=DualHippocampus(HippocampusCfg(n_ec=64,n_dg=256,n_ca3=128),
                              input_dim=64,seed=seed)
        h=memory.episodic
        pairs=[]
        for r in ev:
            q1,q2=(core.compute_stimulus_vec64(r[name]) for name in ("forward","reverse"))
            target1,target2=r["targets"];period=vocab["end"]
            ids=[]
            for q,target in ((q1,target1),(q2,target2)):
                ec=q.unsqueeze(0);dg=h.dg_code(ec);ca3=torch.relu(dg@h.w_dg_ca3.T)
                h.reset_ca3_sequence();h.ca3_store_pair(ca3,ca3);h.ca3_store(ca3);h.reset_ca3_sequence()
                assert memory.store_episode(ec,dg,ca3,0.,0.,language_payload=
                    {"key":str(target),"query":q,"target_ids":[target]})
                ids.append(h.episodes[-1][5]["dht_episode_id"])
            pairs.append((r,q1,q2,ids))
        anchor=sha(memory)
        def observe(q):
            rec=memory.verify(q.unsqueeze(0))
            votes,status,_=memory.language_evidence(SimpleNamespace(**rec),q,[],return_diagnostics=True)
            out=dict(query_sha=data_sha256(q),ids=rec["recalled_episode_ids"],scores=rec["recall_scores"],
                     votes=sorted(votes.items(),key=lambda x:(-x[1],x[0])),status=status,
                     owner_sha=sha(memory))
            assert out["owner_sha"]==anchor and sha(core)==sensory_sha
            return out
        rows=[]
        for r,q1,q2,ids in pairs:
            target1,target2=r["targets"]
            # Use native CA3 imprint into a fresh (per-pair) readout. Its
            # address geometry is different from the DHT owner's replay bank.
            read=DendriticPlateauMatrixReadout(d_vec=64,d_dend=96,max_pos=8,seed=seed)
            p1=ReadoutBanks._imprint_ca3_pole(read,F.normalize(q1,dim=0),r["forward"],[target1],1.)
            t1=read.register_episode_trace(p1,[target1,period])
            before=sha(read)
            append=dict(cue=q2,coordinate_sha256=COORD,stimulus_ids=r["reverse"],
                response_content_ids=[target2],response_ids=[target2,period],f_mod=1.,
                source_id="reverse",split="train",learning_enabled=True)
            try:
                compile_append_candidate(read,[append],{0:"live_experience"},coordinate_sha256=COORD)
                staged="accepted"
            except ValueError as ex:staged=str(ex)
            assert sha(read)==before
            p2=ReadoutBanks._imprint_ca3_pole(read,F.normalize(q2,dim=0),r["reverse"],[target2],1.)
            t2=read.register_episode_trace(p2,[target2,period])
            # Unit-sphere common midpoint. Both distinct event targets are
            # compatible with perturbation budget >= the same radius.
            u,v=unit(q1),unit(q2);mid=unit(u+v);mid32=mid.float()
            bound=float((u-mid).norm())
            actual_dists=[float((unit(mid32)-z).norm()) for z in (u,v)]
            raw_alt=core.compute_stimulus_vec64(r["alternate"])
            aligned=core.compute_stimulus_vec64(transport_event(r["alternate"],[alignment]))
            assert torch.equal(aligned,q1)
            rec_f,rec_r=observe(q1),observe(q2)
            midrec=observe(mid32)
            absent=observe(core.compute_stimulus_vec64(transport_event(r["negative_relation"],[alignment])))
            rows.append(dict(family=r["family"],ids=ids,targets=r["targets"],
                       pair_cos=float(u@v),chord=float((u-v).norm()),
                       identifiability_max_radius=bound,actual_midpoint_distances=actual_dists,
                       raw_alt_distance=float((unit(raw_alt)-u).norm()),
                       aligned_alt_distance=float((unit(aligned)-u).norm()),
                       imprint_ids=[p1,p2],trace_status=[t1,t2],
                       append_outcome=staged,trace_after=read.episode_trace(p1),
                       native_readout_rows=int(len(read.w_ca3_attractors)),
                       dht_forward=rec_f,dht_reverse=rec_r,dht_midpoint=midrec,dht_absent=absent))
        assert sha(memory)==anchor and sha(core)==sensory_sha
    return rows



def rejection_witness(seed=7):
    """Single real pole controls both sides of the actual acceptance cap."""
    readout,_,novel=fixture(seed=seed,count=1)
    anchor=sha(readout)
    w=unit(readout.w_ca3_attractors[0])
    t=unit(novel.double()-(novel.double()@w)*w)
    rows=[]
    for cosine,kind in ((.405,"rejection"),(.395,"acceptance")):
        q=(cosine*w+math.sqrt(1-cosine*cosine)*t).float()
        c=certificate(readout,q)
        n=actual(readout,q)
        assert c["kind"]==kind and c["winner"]==n["winner"]
        witnesses=[actual(readout,direction_at_fraction(c["u"],c["point"],k))
                   for k in (.99,1.01)]
        assert witnesses[0]["winner"]==n["winner"]!=witnesses[1]["winner"]
        rows.append(dict(kind=kind,cosine=cosine,radius=c["radius"],actual=n,
                         witnesses=witnesses,owner_sha=anchor))
        assert sha(readout)==anchor
    return rows


def sdr_gate_witness(seed=7):
    """Actual hybrid gate discontinuity: fixed native SDR, tiny cue move."""
    base,episodes,novel=fixture(seed=seed,count=1)
    readout=native_serial(base,episodes)
    anchor=sha(readout)
    w=unit(readout.w_ca3_attractors[0])
    t=unit(novel.double()-(novel.double()@w)*w)
    sdr=readout.w_ca3_sdr[0].clone()
    results=[]
    for cosine in (.00999,.01001):
        q=(cosine*w+math.sqrt(1-cosine*cosine)*t).float()
        results.append(dict(q=q.tolist(),actual_cos=float(readout.w_ca3_attractors[0]@F.normalize(q,dim=0)),
                         no_sdr=actual(readout,q),with_sdr=actual(readout,q,sdr)))
    assert results[0]["with_sdr"]["winner"]==-1
    assert results[1]["with_sdr"]["winner"]==0
    assert results[0]["no_sdr"]["winner"]==results[1]["no_sdr"]["winner"]==-1
    assert sha(readout)==anchor
    return dict(seed=seed,rows=results,owner_sha=anchor,
                chord=float((unit(torch.tensor(results[0]["q"]))-unit(torch.tensor(results[1]["q"]))).norm()))


if __name__=="__main__":
    torch.set_num_threads(1)
    print(json.dumps({"sphere":{s:sphere_sweep(s) for s in (7,19,31,43)},
                      "role":{s:role_geometry(s) for s in (7,19,31)},
                      "sdr_gate":{s:sdr_gate_witness(s) for s in (7,19,31,43)},
                      "cap":{s:rejection_witness(s) for s in (7,19,31,43)}},
                     sort_keys=True,indent=2))
