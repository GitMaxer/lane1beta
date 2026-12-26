"""Train only population rows of one existing SLL from real matched onsets."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
from pathlib import Path
from types import SimpleNamespace
import sys
import json

sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from rescore_population_credit import load, require, select
from analyze_voice_cells import geometry, measure
from isolate_voice_cell_credit import restricted
from probe_voice_history_swap import history_pairs


def describe(packet):
    import torch
    from ziwago.cognition.language.cell_binding import bind_voltage
    fs = [SimpleNamespace(**v) for v in packet["frames"]]
    require(packet["prep_tick"] < fs[0].tick_id, "Current onset precedes prep")
    x = packet["x"]
    codes = {"native":x[384:512], "cell":packet["cell"]}
    for kind in ("contact","carrier"):
        for control in ("intact","current","past","rotate"):
            codes[f"{kind}_{control}"] = bind_voltage(fs,representation=kind,history=control)
    stats = dict(routed=0,now=0,past_only=0,neither=0,prior=0)
    for f in fs:
        for z, (ids,now,prior,_) in f.voltage_rows.items():
            own = f.cell_source_mass[z,ids] > 0
            immediate = now[:,0].norm(dim=1)>0
            delayed = prior[:,0].norm(dim=1)>0
            actual = f.cell_contacts[z][0]
            direct = torch.isin(ids,actual)
            require(not (immediate & ~direct).any(), "Attributed an absent FF transmission")
            stats["routed"] += int(own.sum())
            stats["now"] += int((own & immediate).sum())
            stats["prior"] += int((own & delayed).sum())
            stats["past_only"] += int((own & ~immediate & delayed).sum())
            stats["neither"] += int((own & ~immediate & ~delayed).sum())
    require(stats["routed"] == stats["now"]+stats["past_only"]+stats["neither"],"Partition")
    return codes,stats


def main(folder,n):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop as SLL
    from ziwago.cognition.language.local_projector import LocalProjector
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    base=torch.load(folder.parent/"voice_dynamic_binding"/f"bound{n}.pt",map_location="cpu",weights_only=True)
    records=load(folder,f"record{n}")
    obs={r["tag"]:r for r in select(records,"onset")}
    teachers=[r for s in (folder.parent/"voice_role_code"/f"fit_phase{n}.log").read_text(
        encoding="utf-8").splitlines() if s.startswith("{") and (r:=json.loads(s))["stage"]=="capture"]
    entries={}
    def collect(tag):
        p=torch.load(folder/f"frames{n}"/(tag+".pt"),map_location="cpu",weights_only=True)
        require(voice.fingerprint(p["x"])==obs[tag]["feature"], "Corrupt packet")
        codes,stats=describe(p)
        voice.record(stage="timing",tag=tag,norms={k:float(v.norm()) for k,v in codes.items()},**stats)
        entries[tag]=dict(x=p["x"],target=obs[tag]["target"],codes=codes)

    cold=[f"cold_{i}" for i in range(16)]
    warm=[f"warm_{i}" for i in range(16)]
    require(len(obs)==96 and len(teachers)==16, "Unexpected support")
    for a,b,t in zip(cold,warm,teachers,strict=True):
        require(t["prompt"]==obs[a]["prompt"]==obs[b]["prompt"] and
                t["trace"][0]["target"]==obs[a]["target"]==obs[b]["target"] and
                t["trace"][0]["vector"]==obs[a]["feature"], "Teaching mismatch")
        collect(a)
        collect(b)

    loop=SimpleNamespace(token_ids=base["ids"],d_features=516,w_projector=base["W"].clone(),
                         last_spike_nonzero=True)
    torch.testing.assert_close(restricted(base["W"],base["statistics"]),base["W"],atol=1e-6,rtol=1e-5)
    arms={"original":("native",base["W"])}
    architectures={"native":SLL.ARCHITECTURE,"contact_intact":SLL.VOLTAGE_CONTACT,
                   "carrier_intact":SLL.VOLTAGE_CARRIER}
    for code in ("native","contact_current","contact_intact","carrier_current","carrier_intact"):
        learner=LocalProjector.resume(loop,base["statistics"])
        learner.retract(torch.stack([entries[k]["x"] for k in cold]),[entries[k]["target"] for k in cold])
        for state,keys in (("cold",cold),("stream",warm)):
            for k in keys:
                sample=entries[k]
                loop.last_features=sample["x"].clone()
                loop.last_features[384:512]=sample["codes"][code]
                require(learner.observe(loop,sample["target"]),"Training without evidence")
            stats=learner.state_dict()
            w=restricted(base["W"],stats)
            arm=code+"_"+state
            arms[arm]=(code,w)
            voice.record(stage="fit",arm=arm,hash=voice.fingerprint(w),rows=len(keys),counts=stats["counts"].tolist(),
                         changed_norm=float((w-base["W"]).norm()))
            if state=="stream" and code in architectures:
                # The constrained optimum is not compatible with a full refit on resume.
                cfg=dict(base["cfg"],onset_code="native" if code=="native" else "voltage-"+code.split("_")[0])
                data={k:v for k,v in base.items() if k!="statistics"}
                data.update(cfg=cfg,W=w,architecture_id=architectures[code])
                with (folder/f"{code}{n}.pt").open("xb") as f:
                    torch.save(data,f)
    # No held-out frames are used to set a coefficient, profile or row of W.
    parents={r["key"]:r["parent"] for r in select(records,"paired")}
    cohort=[dict(r,parent=parents[k.split("_",1)[1]]) for k,r in obs.items()
            if k.startswith(("source_","donor_"))]
    groups=history_pairs(cohort)
    require(len(groups)==32 and not ({r["prompt"] for r in cohort}&{obs[k]["prompt"] for k in cold}),
            "Incomplete or contaminated evaluation")
    for r in cohort:
        collect(r["tag"])
    src,alt,other=zip(*groups)
    for code in entries[cold[0]]["codes"]:
        vectors={k:v["codes"][code] for k,v in entries.items()}
        voice.record(stage="geometry",arm=code,**geometry(vectors,src,alt,other))
    for arm,(code,w) in arms.items():
        vectors={k:v["codes"][code] for k,v in entries.items()}
        measure(arm,w,vectors,entries,src,alt,base["ids"])
        if arm.endswith("_intact_stream"):
            for control in ("current","rotate","past"):
                key=code.replace("intact",control)
                measure(arm+"_"+control,w,{k:v["codes"][key] for k,v in entries.items()},
                        entries,src,alt,base["ids"])
    voice.record(stage="checked",seed=n,ids=base["ids"],frozen=base["frozen"])


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]))
