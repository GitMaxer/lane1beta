"""Onset-only sparse contact capture on the locked bound42/43 role task."""
from pathlib import Path
import sys
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from probe_voice_role_fork import marker
from rescore_population_credit import load, require, select


def frozen_frame(frame):
    names = ("spikes_by_zone", "mesh_activity", "mesh_final_source", "zone_afferents",
             "cell_source_mass")
    return dict(tick_id=frame.tick_id, **{k:getattr(frame,k).detach().clone() for k in names},
                voltage_rows=getattr(frame, "voltage_rows", None),
                cell_contacts={int(z):(ids.clone(),values.clone())
                               for z,(ids,values) in frame.cell_contacts.items()})


def capture(core, cfg, row, limit, destination, tag):
    import torch
    from ziwago.cognition.language.cell_binding import bind_contacts
    loop=core.spiking_language_loop
    real=loop.step
    observed=[]
    def step(*args, **kwargs):
        cortex = core.moe_cortex
        prepared = getattr(cortex, "_query_integration", None)
        prep_tick = int(cortex.global_clock_tick)
        if not observed and getattr(cortex, "capture_query_integration", False):
            require(bool(prepared) and all(t["tick"] <= prep_tick for t in prepared.values()),
                    "Missing preparatory voltage")
        scores, out=real(*args, **kwargs)
        if not observed:
            require(out.language_onset and loop.last_spike_nonzero,"Missing fresh onset")
            frames=out.zone_event_frames
            if prepared is not None:
                require(prep_tick < frames[0].tick_id and cortex._query_integration is None
                        and all(f.voltage_rows is not None for f in frames), "Lost voltage clock")
            field=torch.stack([f.spikes_by_zone for f in frames])
            require(voice.fingerprint(field)==row["raster"], "Changed cortical raster")
            for f in frames:
                torch.testing.assert_close(f.cell_source_mass.sum(),
                        f.mesh_activity[f.mesh_final_source>=0].sum())
            x=loop.last_features.clone()
            torch.testing.assert_close(scores,torch.tensor(row["address"]["scores"]))
            torch.testing.assert_close(x@loop.w_projector,scores)
            if "x" in row:
                require(torch.equal(x,torch.tensor(row["x"])), "Branch features changed")
            observed.append(dict(x=x,prep_tick=prep_tick,frames=[frozen_frame(f) for f in frames],
                                cell=bind_contacts(frames)))
        return scores,out
    with patch.object(loop,"step",step):
        result=voice.generate(core,row["prompt"],cfg,limit,continuous=True)
    require(all(row[k]==result[k] for k in ("ids","ticks","spikes","poles","winners","resonance")),
            "Contact capture changed generation")
    (sample,)=observed
    with (destination/(tag+".pt")).open("xb") as file:
        torch.save(sample,file)
    voice.record(stage="onset",tag=tag,target=row["target"],profile=cfg["seed"],
                 feature=voice.fingerprint(sample["x"]),contact=float(sample["cell"].norm()),**result)


def main(profile, folder, *, resume_train=False, voltage=False):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    torch.set_grad_enabled(False)
    data=torch.load(profile,map_location="cpu",weights_only=True)
    cfg=data["cfg"]
    n=cfg["seed"]
    np.random.seed(n)
    prior=folder.parent/"voice_population_credit"
    cold=select(load(prior,f"live{n}_r1"),"onset",arm="train")
    warm=select(load(prior,f"fit{n}"),"observation")
    branches=select(load(prior,f"fork{n}"),"fork")
    require(len(cold)==len(warm)==16 and len(branches)==32,"Cohort mismatch")
    core=voice.build(cfg)
    voice.restore(core,data,"native")
    cortex=core.moe_cortex
    cortex.capture_cell_contacts=True
    if voltage:
        cortex.capture_query_integration=True
        cortex._query_integration=None
    mesh=cortex.synaptic_mesh
    destination=folder/f"frames{n}"
    if not resume_train:
        destination.mkdir(exist_ok=False)
        with (destination/"layout.pt").open("xb") as f:
            torch.save(dict(targets=mesh.zone_targets,weights=mesh.zone_connection_weights),f)
    parent=marker(core)
    def check():
        require(marker(core)==parent and voice.frozen(core)==data["frozen"]
                and torch.equal(core.spiking_language_loop.w_projector,data["W"])
                and all(torch.equal(getattr(core.dendritic_plateau_readout,k),data["memory"][k])
                        for k in voice.BANK),"Changed parent")
    voice.record(stage="spec",profile=n,config=cfg,parent=parent,projector=voice.fingerprint(data["W"]))
    if resume_train:
        import json
        layout=torch.load(destination/"layout.pt",map_location="cpu",weights_only=True)
        require(torch.equal(layout["targets"],mesh.zone_targets)
                and torch.equal(layout["weights"],mesh.zone_connection_weights),"Different wiring")
        previous=[json.loads(line) for line in (folder/f"capture{n}.log").read_text(
            encoding="utf-8").splitlines() if line.startswith("{")]
        observed=select(previous,"onset")
        require(len(observed)==32 and select(previous,"spec")[0]["projector"]==voice.fingerprint(data["W"]),
                "Not a complete TRAIN-only archive")
        for i,(obs,r) in enumerate(zip(observed,cold+warm,strict=True)):
            tag=("cold_" if i<16 else "warm_")+str(i%16)
            sample=torch.load(destination/(tag+".pt"),map_location="cpu",weights_only=True)
            require(obs["tag"]==tag and obs["prompt"]==r["prompt"] and obs["ids"]==r["ids"]
                    and voice.fingerprint(sample["x"])==obs["feature"], "Invalid TRAIN archive")
            torch.testing.assert_close(sample["x"]@data["W"],torch.tensor(r["address"]["scores"]))
            voice.record(**obs,reused=True)
    else:
        for i,r in enumerate(cold):
            with core.evaluation_context():
                capture(core,cfg,r,1,destination,f"cold_{i}")
            check()
        for start in range(0,len(warm),8):
            with core.evaluation_context():
                for i,r in enumerate(warm[start:start+8],start):
                    capture(core,cfg,r,8,destination,f"warm_{i}")
            check()
    check()
    voice.record(stage="train_checked",seed=n)
    for block in dict.fromkeys(r["condition"] for r in branches):
        with core.evaluation_context():
            for r in select(branches,"fork",condition=block):
                before=marker(core)
                # The historical run did not seed global NumPy. Its opaque RNG
                # digest is not a reproducible cross-process ID. Within this
                # process require exact rollback including NumPy. Across runs
                # compare every saved feature, raster, score and trajectory.
                require((before==parent)==(r["index"]==0), "Unexpected state reset")
                key=f"{block}_{r['index']}"
                with core.evaluation_context():
                    require(marker(core)==before, "Fork entry changed")
                    capture(core,cfg,r["donor"],8,destination,"donor_"+key)
                require(marker(core)==before,"Fork restore mismatch")
                capture(core,cfg,r["source"],8,destination,"source_"+key)
                voice.record(stage="paired",key=key,parent=before,archive_parent=r["parent"])
        check()
    voice.record(stage="checked",profile=n,parent=parent,projector=voice.fingerprint(data["W"]))


if __name__=="__main__":
    if sys.argv[3:] not in ([],["--resume-train"],["--voltage"]):
        raise SystemExit("Use --voltage for a fresh trace study or --resume-train for legacy contacts")
    main(Path(sys.argv[1]),Path(sys.argv[2]),resume_train=sys.argv[3:]==["--resume-train"],
         voltage=sys.argv[3:]==["--voltage"])
