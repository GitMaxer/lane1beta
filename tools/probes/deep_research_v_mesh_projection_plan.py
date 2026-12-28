#!/usr/bin/env python3
"""V243 matched actual wide native mesh with version-bound projection plan."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_wide_compact_active_drive import event_bins,DIM
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions
from ziwago.config import USSynapseCfg,USNeuronCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex import moe_cortex as mc
from ziwago.research.mesh_batch1_projection_plan import MeshProjectionPlan
from ziwago.organism.trainer_handoff import data_sha256
WIDTHS=(64,256,512)
Z=4
@torch.no_grad()
def run(path,prior,seed):
    rng=np.random.default_rng(seed);inv=[];rows=[]
    with zipfile.ZipFile(path/"Train.zip") as f:
        for record in prior["inventory"]:
            name=record["index"];raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
            if h!=record["sha256"] or rc["cropped"] or data_sha256(x)!=record["input_sha256"]:raise RuntimeError("matched recording drift")
            inv.append(record)
            for width in WIDTHS:
                syns=[GenesisSynapse(DIM,width,USSynapseCfg(density=.1),seed=seed+i) for i in range(Z)];pools=[USNeuronPool(width,USNeuronCfg(stochastic=False)) for _ in range(Z)]
                for s in syns:s.externally_clocked=True;s.learning_enabled=False;s.glutamine_rate=16.;s.w_slow.mul_(2.).clamp_(min=0.)
                for p in pools:p.reset_state(1)
                a=mc.CorticalSynapticMesh(Z,width,seed=seed,connections_per_source=4);b=mc.CorticalSynapticMesh(Z,width,seed=seed,connections_per_source=4)
                zero=torch.zeros(1,width);routing=torch.ones(Z)/Z;native_ns=packed_ns=spikes=admitted=0;mesh_ns=compact_mesh_ns=0
                original=mc._project_zonal_events;t0=time.perf_counter_ns();plan=MeshProjectionPlan(b.zone_targets,b.zone_connection_weights,b.connections_per_source);bind_ns=time.perf_counter_ns()-t0
                for t,v in enumerate(x):
                    ss=[]
                    for s,p in zip(syns,pools):
                        out=p.step(s.drive(v[None]),zero,zero,capture_refractory_dwell=True);r=out.refractory_dwell_summary
                        if not r["valid"] or r["emitted_supra_count"]!=int(out.s.sum()):raise RuntimeError("native soma receipt")
                        ss.append(out.s.clone());s.advance_time(1.,s_pre=v.clamp(0,.35),s_post=out.s[0],decay_weights=False,plasticity_enabled=False)
                    events=torch.stack(ss);spikes+=int(events.sum())
                    t0=time.perf_counter_ns();expected=original(events,a.zone_targets,a.zone_connection_weights,a.connections_per_source);native_ns+=time.perf_counter_ns()-t0
                    t0=time.perf_counter_ns();z,used=plan.project(events,b.zone_targets,b.zone_connection_weights,b.connections_per_source,original);packed_ns+=time.perf_counter_ns()-t0;admitted+=used
                    if not torch.equal(z.view(torch.int32),expected.view(torch.int32)):raise RuntimeError("sparse projection mismatch")
                    t0=time.perf_counter_ns();ar=a.integrate(events,routing,None,t,capture_eligibility=True);mesh_ns+=time.perf_counter_ns()-t0
                    mc._project_zonal_events=lambda s,i,w,k,**kw: plan.project(s,i,w,k,original)[0]
                    try:
                        t0=time.perf_counter_ns();br=b.integrate(events,routing,None,t,capture_eligibility=True);compact_mesh_ns+=time.perf_counter_ns()-t0
                    finally:mc._project_zonal_events=original
                    if data_sha256(vars(ar))!=data_sha256(vars(br)) or data_sha256(vars(a))!=data_sha256(vars(b)):raise RuntimeError("actual complete mesh state mismatch")
                rows.append(dict(seed=seed,index=name,width=width,ticks=len(x),spikes=spikes,admitted=admitted,native_projection_ns=native_ns,packed_projection_ns=packed_ns,bind_ns=bind_ns,native_mesh_ns=mesh_ns,packed_mesh_ns=compact_mesh_ns,logical_dense_edges=len(x)*Z*width*4,logical_active_edges=spikes*4))
            if len(inv)==8:break
    return dict(seed=seed,inventory=inv,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);prior=json.loads(a.matched_inventory.read_text());runs=[];rows=[]
    if prior["asset_hashes"]!=m:raise ValueError("matched source manifest drift")
    for p in prior["runs"]:
        seed=p["seed"];r=run(a.assets,p,seed);rows.extend(r.pop("rows"));runs.append(r);print(seed,flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,matched_source=str(a.matched_inventory),repeat_source_intentional=True,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for width in WIDTHS:
        v=[r for r in rows if r["width"]==width];metrics[width]={k:sum(r[k] for r in v) for k in ("ticks","spikes","admitted","native_projection_ns","packed_projection_ns","bind_ns","native_mesh_ns","packed_mesh_ns","logical_dense_edges","logical_active_edges")}
    s=dict(metrics=metrics,actual_native_sensor_ticks=Z*sum(r["ticks"] for r in rows),actual_native_mesh_calls=2*sum(r["ticks"] for r in rows),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
