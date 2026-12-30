#!/usr/bin/env python3
"""Detached native-width readout diagnostics, actual archived fields only; no W/Flat."""
from __future__ import annotations
import argparse,base64,collections,hashlib,json,gzip,math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cortex.moe_cortex import ZoneEventFrame

BLOCKS=(("afferent",0,64),("history",64,128),("binding",128,384),("population",384,512),("rates",512,516))
ARMS=("stock","key_only","source_cue","common_cue_sham")
SEED=4057+19
def req(v,m):
    if not v:raise RuntimeError(m)
def sha(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def decode(t):
    if t is None:return None
    b=base64.b64decode(t["b64"],validate=True)
    req(hashlib.sha256(b).hexdigest()==t["sha256"],"actual raw tensor SHA")
    a=np.frombuffer(b,dtype=np.dtype(t["dtype"]))
    req(a.size==math.prod(t["shape"])and np.isfinite(a).all(),"actual finite raw tensor")
    return torch.from_numpy(a.copy()).reshape(t["shape"])
def native_loop(width):
    # Actual native SLL initializer only: no Cortex/Mesh owner, no vocabulary W.
    c=SimpleNamespace(n_in=64,neurons_per_column=width,n_columns=4)
    l=CoincidenceLanguageLoop(c,seed=SEED)
    req(l.w_projector.numel()==0 and l.d_features==516 and l.architecture_id==l.ARCHITECTURE,"native owner-free SLL initializer")
    return l
def basis(l):return l.mesh_vector_encoder.reshape(-1,128,256).sum(0)
def cosine(a,b):
    x=a.detach().double().flatten();y=b.detach().double().flatten()
    den=float(x.norm()*y.norm())
    return float((x@y)/den)if den else None
def median(xs):return float(np.median(xs))if xs else None
def archived_frame(p,width):
    # Honest partial native schema: all captured fields actual; zone_afferents
    # are NOT in this archive, hence never call full grounded_zone_trace here.
    s,m,src,weights,winner,inp=map(decode,(p["spikes"],p["mesh"],p["final"],p["weights"],p["winner"],p["input"]))
    req(s.shape==(4,1,width)and m.shape==src.shape==winner.shape==(1,width)and weights.shape==(4,),"actual physical frame shape")
    req(s.dtype.is_floating_point and m.dtype.is_floating_point and src.dtype in (torch.int32,torch.int64)and winner.dtype in (torch.int32,torch.int64),"actual frame dtype")
    active=tuple(p["active"]);req(all(type(i)is int and 0<=i<4 for i in active)and len(set(active))==len(active),"exact actual active identities")
    mask=torch.tensor([i in active for i in range(4)],dtype=torch.bool)
    selected=src[0]>=0;support=mask&(weights>0)&(s[:,0]>0).any(1)
    req(bool(((s==0)|(s==1)).all()and ((~mask)[:,None,None]*s==0).all()and (m>=0).all()and(m<=2).all()and ((m>0)==(src!=-1)).all()and ((src>=-2)&(src<4)).all()and ((winner>=-1)&(winner<4)).all()and ((~selected)|(winner[0]==src[0])).all()and ((~selected)|support[src[0].clamp_min(0).long()]).all()),"actual captured same-tick schema validity")
    # zone_afferents absent; do not generate or infer them from router_input.
    router=decode(p["router"])
    f=ZoneEventFrame(tick_id=p["tick"],active_zone_ids=active,zone_weights=weights,spikes_by_zone=s,
                    mesh_activity=m,mesh_winner_zones=winner,mesh_final_source=src,zone_afferents=None,router_input=router)
    stats=dict(tick=p["tick"],route_weight_sha=p["weights"]["sha256"],route_weights=weights.tolist(),
               spike_shape=list(s.shape),mesh_shape=list(m.shape),input_shape=list(inp.shape),
               physical_mesh_sha=p["mesh"]["sha256"],final_source_sha=p["final"]["sha256"],
               zonal_spike_fraction=[float((s[i]>0).float().mean())for i in range(4)],
               final_source_fraction=[float((src==z).float().mean())for z in (-2,-1,0,1,2,3)],
               final_source_mass_per_cell=[float((m*(src==z)).sum()/width)for z in (-2,-1,0,1,2,3)])
    return f,stats
def read_archive(path,width,loop):
    op=gzip.open if path.suffix==".gz"else open;raw=hashlib.sha256();start=None;terminal=None;rows={};writer={}
    with op(path,"rb")as f:
        for l in f:
            if not l.strip():continue
            raw.update(l);r=json.loads(l)
            if r["stage"]=="start":start=r
            elif r["stage"]=="terminal":terminal=r
            elif r["stage"]=="writer"and r["arm"]not in writer:writer[r["arm"]]=r["receipt"]["matrix_before"]
            elif r["stage"]=="panel"and r["tag"]=="pre":
                key=(r["arm"],r["key"])
                req(key not in rows and r["W_after"]==start["W"]and r["owner_after"]==start["owner"],"actual pristine source owner/W")
                comp=next(x for x in r["events"]if x["stage"]=="decoder_component"and x["pos"]==0)
                actual=decode(comp["read"]);req(actual.shape==(516,)and actual.dtype==torch.float32,"actual native read516")
                fs=[];st=[]
                for x in r["events"]:
                    if x["stage"]=="physical"and x["position"]==0 and not x["prep"]:
                        f,stats=archived_frame(x,width);fs.append(f);st.append(stats)
                req(fs and all(b.tick_id>a.tick_id for a,b in zip(fs,fs[1:])),"actual first-position physical frames")
                # Parent actual mesh projection (available archived inputs only).
                # No grounded_zone_trace or full coincidence read reconstruction
                # from missing zone_afferents; use observed first64 u as evidence.
                native=SpikingLanguageLoop.cortical_features(loop,SimpleNamespace(zone_event_frames=tuple(fs)),mode="normal")
                req(loop.last_spike_nonzero,"actual archive Mesh final-zonal event")
                population=loop.last_mesh_vector_bins.mean(0)@loop.temporal_encoder
                if bool(population.norm()>1e-6):population=F.normalize(population,dim=0)
                u=actual[:64];prior=torch.zeros_like(u)
                binding=F.normalize((torch.cat((u,prior))@basis(loop)).square(),dim=0)
                rates=native[-4:]
                rows[key]=dict(actual=actual,stats=st,detached_blocks=dict(binding=binding,population=population,rates=rates),
                               matches=dict(binding_max_abs=float((binding-actual[128:384]).abs().max()),population_max_abs=float((population-actual[384:512]).abs().max()),rates_max_abs=float((rates-actual[512:516]).abs().max()),
                                            binding_hash_equal=sha(binding)==sha(actual[128:384]),population_hash_equal=sha(population)==sha(actual[384:512]),rates_hash_equal=sha(rates)==sha(actual[512:516])),
                               owner=r["owner_after"],W=r["W_after"])
    req(start and terminal and terminal["status"]=="COMPLETE"and len(rows)==128,"complete pristine archive")
    req(set(writer)==set(ARMS)and all(v==sha(loop.mesh_vector_encoder)for v in writer.values()),"actual archived first writer initial E SHA equals isolated exact initializer")
    return dict(start=start,rows=rows,writer_E_SHA=writer,raw_sha=raw.hexdigest())

def run(base,scale):
    torch.set_num_threads(1);a,b=native_loop(256),native_loop(512)
    x,y=read_archive(base,256,a),read_archive(scale,512,b)
    req(x["start"]["seed"]==y["start"]["seed"]==4057 and x["start"]["W"]==y["start"]["W"]and x["start"]["source_witnesses"]==y["start"]["source_witnesses"]and x["start"]["cases"]==y["start"]["cases"],"same frozen native source/teacher/witness/initial W")
    req(set(x["rows"])==set(y["rows"]),"same exact paired pre source keys")
    E0,E1=a.mesh_vector_encoder,b.mesh_vector_encoder;B0,B1=basis(a),basis(b);T0,T1=a.temporal_encoder,b.temporal_encoder
    init=dict(seed=SEED,base_E_SHA=sha(E0),scale_E_SHA=sha(E1),actual_first_writer_E_hash_matches=True,base_E_norm=float(E0.norm()),scale_E_norm=float(E1.norm()),
              scaled_E_prefix_max_abs=float((E0*math.sqrt(256)-E1[:256]*math.sqrt(512)).abs().max()),binding_basis_cosine=cosine(B0,B1),binding_basis_norm_base=float(B0.norm()),binding_basis_norm_scale=float(B1.norm()),
              base_T_initializer_SHA=sha(T0),scale_T_initializer_SHA=sha(T1),T_initializer_cosine=cosine(T0,T1),T_actual_archived_hash_available=False,
              native_Mesh_zone_connection_weight_hash_available=False,reason="physical weights field is actual router zone_weights [4], not sparse Mesh synaptic weights/topology")
    cases=[];tot=collections.defaultdict(list)
    for k,r in x["rows"].items():
        q=y["rows"][k];u,v=r["actual"],q["actual"]
        bs={}
        for name,lo,hi in BLOCKS:
            p,z=u[lo:hi],v[lo:hi]
            row=dict(cosine=cosine(p,z),L2_squared=float((p.double()-z.double()).square().sum()),base_norm=float(p.double().norm()),scale_norm=float(z.double().norm()),exact_equal=sha(p)==sha(z))
            bs[name]=row;tot[name].append(row)
        f0,f1=r["stats"],q["stats"]
        cases.append(dict(arm=k[0],source=k[1],blocks=bs,base_detached_component_matches=r["matches"],scale_detached_component_matches=q["matches"],base_actual_first_frames=f0,scale_actual_first_frames=f1,
                          aligned_route_weight_equal=sum(z["route_weight_sha"]==w["route_weight_sha"]for z,w in zip(f0,f1)),aligned_frames=min(len(f0),len(f1))))
    total=sum(z["L2_squared"]for v in tot.values()for z in v)
    summary={}
    for name,v in tot.items():
        d=sum(z["L2_squared"]for z in v)
        summary[name]=dict(median_cosine=median([z["cosine"]for z in v if z["cosine"]is not None]),L2_squared_sum=d,fraction_of_total_L2_squared=d/total,
                           median_base_norm=median([z["base_norm"]for z in v]),median_scale_norm=median([z["scale_norm"]for z in v]),exact_equal=sum(z["exact_equal"]for z in v))
    matches={}
    for name,rows in (("base",x["rows"]),("scale",y["rows"])):
        matches[name]={block:dict(exact_hash_equal=sum(z["matches"][block+"_hash_equal"]for z in rows.values()),max_abs_error=max(z["matches"][block+"_max_abs"]for z in rows.values()))for block in ("binding","population","rates")}
    return dict(base_raw_SHA=x["raw_sha"],scale_raw_SHA=y["raw_sha"],seed=4057,actual_initial_W_SHA=x["start"]["W"],owner_allocated=False,initializer=init,actual_read_block_summary=summary,
                detached_native_parent_projection_matches=matches,actual_first_frames_aligned=sum(r["aligned_frames"]for r in cases),actual_first_route_weight_hash_equal=sum(r["aligned_route_weight_equal"]for r in cases),
                cases=cases,limits="Actual archived mesh activity/final source/spikes/router weights captured. Missing zone_afferents not reconstructed. Parent projection uses native method on actual available schema, binding uses observed first64 u; T deterministic initializer not independently archived, compare output block to actual. No W matrix reconstructed, no whole owner/new cognition outcome.")
def main():
    p=argparse.ArgumentParser();p.add_argument("base",type=Path);p.add_argument("scale",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=run(a.base,a.scale)
    with a.out.open("x")as f:json.dump(res,f,sort_keys=True,allow_nan=False,indent=2)
    print(json.dumps({k:res[k]for k in ("initializer","actual_read_block_summary","detached_native_parent_projection_matches","actual_first_frames_aligned","actual_first_route_weight_hash_equal")},indent=2))
if __name__=="__main__":main()
