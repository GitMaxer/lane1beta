"""One train-only repeatability estimate and an afferent control, single decoder."""
from pathlib import Path
from types import SimpleNamespace
import sys
import json
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from rescore_population_credit import load, require, select
from analyze_voice_cells import geometry, measure
from probe_voice_role_fork import marker


def calibrate(directory, reference, loop):
    import torch
    from ziwago.cognition.language.cell_binding import bind_contacts
    from ziwago.cognition.language.local_projector import LocalProjector
    from voice_contact_reliability import estimate, event_contrasts, project
    n=reference["cfg"]["seed"]
    path=directory/f"frames{n}"
    log=load(directory,f"record{n}")
    obs={r["tag"]:r for r in select(log,"onset")}
    primary=["source_"+r["key"] for r in select(log,"paired")]
    alt=[s.replace("source_","donor_") for s in primary]
    lookup={obs[k]["prompt"]:k for k in alt}
    other=[lookup[obs[k]["prompt"]] for k in primary]
    teacher_path=directory.parent/"voice_role_code"/f"fit_phase{n}.log"
    teachers=[r for s in teacher_path.read_text(encoding="utf-8").splitlines()
              if s.startswith("{") and (r:=json.loads(s))["stage"]=="capture"]
    entries={}
    def packet(k):
        obj=torch.load(path/f"{k}.pt",map_location="cpu",weights_only=True)
        require(voice.fingerprint(obj["x"])==obs[k]["feature"], "Feature drift")
        frames=[SimpleNamespace(**v) for v in obj["frames"]]
        entries[k]=dict(x=obj["x"],target=obs[k]["target"],cell=obj["cell"],
                        zone=bind_contacts(frames,control="zone"))
        return entries[k]
    cold=[f"cold_{i}" for i in range(16)]
    repeats=[]
    for i,(k,t) in enumerate(zip(cold,teachers,strict=True)):
        other_k=f"warm_{i}"
        require(obs[k]["prompt"]==obs[other_k]["prompt"]==t["prompt"]
                and obs[k]["target"]==t["trace"][0]["target"]
                and obs[k]["feature"]==t["trace"][0]["vector"], "Unpaired TRAIN episode")
        repeats.append((t["prompt"],packet(k),packet(other_k)))
    a,b=event_contrasts(repeats)
    gain=estimate(a,b)
    # A null with all non-identity cyclic shifts, for diagnosis only.
    controls=[estimate(a,b.roll(i,0)).mean().item() for i in range(1,len(a))]
    voice.record(stage="calibration",pairs=len(a),gain=gain.tolist(),
                 gain_mean=gain.mean().item(),shift_means=controls)
    saved={}
    for arm,g in (("zone",torch.zeros_like(gain)),("stable",gain)):
        learner=LocalProjector.resume(loop,reference["statistics"])
        learner.retract(torch.stack([entries[k]["x"] for k in cold]),[entries[k]["target"] for k in cold])
        for k in cold:
            row=entries[k]
            x=row["x"].clone()
            x[384:512]=project(row["cell"],row["zone"],g)
            learner.observe(SimpleNamespace(token_ids=loop.token_ids,last_features=x,last_spike_nonzero=True),
                            row["target"])
        learner.commit(loop)
        saved[arm]=dict(W=loop.w_projector.clone(),gain=g)
        voice.record(stage="calibrated_W",arm=arm,W=voice.fingerprint(loop.w_projector))
    with (directory/f"repeatability{n}.pt").open("xb") as f:
        torch.save(saved,f)
    # All training ends before any evaluation activation is read.
    for k in primary+alt:
        packet(k)
    for arm,item in saved.items():
        code={k:project(v["cell"],v["zone"],item["gain"]) for k,v in entries.items()}
        voice.record(stage="geometry",arm=arm,**geometry(code,primary,alt,other))
        measure(arm,item["W"],code,entries,primary,alt,reference["ids"])
    return saved


def main(directory,n):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    from ziwago.cognition.language import cell_binding
    from voice_contact_reliability import project
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    np.random.seed(n)
    base=torch.load(directory.parent/"voice_dynamic_binding"/f"bound{n}.pt",
                    map_location="cpu",weights_only=True)
    data=torch.load(directory/f"cell{n}.pt",map_location="cpu",weights_only=True)
    core=voice.build(data["cfg"])
    voice.restore(core,data,"native")
    start=marker(core)
    loop=core.spiking_language_loop
    require(base["ids"]==data["ids"] and base["frozen"]==data["frozen"],"Incompatible profiles")
    trained=calibrate(directory,base,loop)
    reference=select(load(directory.parent/"voice_population_credit",f"fork{n}"),"fork")
    original=cell_binding.bind_contacts
    def read(frames):
        cell=original(frames)
        return project(cell,original(frames,control="zone"),gain)
    # All four use the same initialized brain, cloned statistics and vocab.
    # A cyclic one-turn change in initial context is a new presentation order.
    grouped={block:select(reference,"fork",condition=block)
             for block in dict.fromkeys(r["condition"] for r in reference)}
    shifted=grouped["direct"][1:]+grouped["direct"][:1]
    # Instantiate the original SLL with its native layout. Never relabel a
    # trained projector or load a checkpoint into a different architecture.
    native=type(loop)(core.moe_cortex,seed=n+19)
    native.ensure_tokens(base["ids"])
    native.stop_on_zonal_event=loop.stop_on_zonal_event
    native.w_projector.copy_(base["W"])
    require(native.architecture_id==base["architecture_id"]
            and torch.equal(native.mesh_vector_encoder,loop.mesh_vector_encoder)
            and torch.equal(native.temporal_encoder,loop.temporal_encoder),"Native SLL mismatch")
    for arm,params in dict(native=base,cell=data,**trained).items():
        gain=params.get("gain")
        receiver=native if arm=="native" else loop
        receiver.w_projector.copy_(params["W"])
        schedules=dict(grouped) if arm in trained else {}
        schedules["shifted"]=shifted
        with patch.object(core,"spiking_language_loop",receiver), patch.object(
                cell_binding,"bind_contacts",read if gain is not None else original):
            for name,rows in schedules.items():
                with core.evaluation_context():
                    require(marker(core)==start,"Starting point changed")
                    for i,row in enumerate(rows):
                        prompt=row["source"]["prompt"]
                        result=voice.generate(core,prompt,data["cfg"],8,continuous=True)
                        expected=row["source"]["expected"]
                        gold=core.encode_text(expected)+[core.eos_token_id]
                        voice.record(stage="free",arm=arm,condition=name,index=i,
                                     target=gold[0],expected=expected,
                                     first=result["ids"][:1]==gold[:1],full=result["ids"]==gold,
                                     **result)
                require(marker(core)==start and torch.equal(receiver.w_projector,params["W"]),
                        "Branch did not roll back")
    loop.w_projector.copy_(data["W"])
    require(voice.frozen(core)==data["frozen"]
            and all(torch.equal(getattr(core.dendritic_plateau_readout,k),data["memory"][k])
                    for k in voice.BANK),"Unexpected parameter or bank drift")
    voice.record(stage="checked",seed=n,ids=data["ids"],parent=start)


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]))
