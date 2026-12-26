"""Paired, label-free contrast calibration followed by a local SLL row update."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from rescore_population_credit import load, require, select
from analyze_voice_cells import geometry, measure
from isolate_voice_cell_credit import restricted
from probe_voice_history_swap import history_pairs


def pairs(rows):
    by_scene = {}
    for key, prompt in rows:
        event, sep, question = prompt.partition(". ")
        require(sep and question and event, "Missing teaching boundary")
        by_scene.setdefault(event, []).append((key,question))
    require(len(by_scene)>=2 and all(len(p)==2 and p[0][1]!=p[1][1] for p in by_scene.values()),
            "Expected two different views for each teaching event")
    return [[x[0] for x in group] for group in by_scene.values()]


def main(folder,n,*,joint=False):
    import json
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    from ziwago.cognition.language.role_product import role_product, fit_product
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop as SLL
    from ziwago.cognition.language.local_projector import LocalProjector
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    original=torch.load(folder.parent/"voice_dynamic_binding"/f"bound{n}.pt",map_location="cpu",weights_only=True)
    records=load(folder,f"record{n}")
    obs={r["tag"]:r for r in select(records,"onset")}
    teachers=[r for s in (folder.parent/"voice_role_code"/f"fit_phase{n}.log").read_text(
        encoding="utf-8").splitlines() if s.startswith("{") and (r:=json.loads(s))["stage"]=="capture"]
    entries={}
    def collect(tag):
        p=torch.load(folder/f"frames{n}"/(tag+".pt"),map_location="cpu",weights_only=True)
        require(voice.fingerprint(p["x"])==obs[tag]["feature"] and any(
            (v["mesh_final_source"]>=0).any() for v in p["frames"]), "Invalid observed onset")
        entries[tag]=dict(x=p["x"],target=obs[tag]["target"])
    cold=[f"cold_{i}" for i in range(16)]
    warm=[f"warm_{i}" for i in range(16)]
    teaching=cold+warm
    for a,b,t in zip(cold,warm,teachers,strict=True):
        require(t["prompt"]==obs[a]["prompt"]==obs[b]["prompt"] and
                t["trace"][0]["target"]==obs[a]["target"]==obs[b]["target"] and
                t["trace"][0]["vector"]==obs[a]["feature"], "Teaching mismatch")
        collect(a)
        collect(b)
    groups=pairs([(k,obs[k]["prompt"]) for k in cold])+pairs([(k,obs[k]["prompt"]) for k in warm])
    signals=torch.stack([torch.stack([entries[k]["x"][:64] for k in group]) for group in groups])
    basis=fit_product(signals)
    null_basis=fit_product(torch.stack((signals[:,0],signals[:,1].roll(1,dims=0)),1))
    voice.record(stage="calibration",pairs=groups,axis=basis["axis"].tolist(),
                 scale=float(basis["scale"]),center=basis["center"].tolist())
    loop=SimpleNamespace(token_ids=original["ids"],d_features=516,w_projector=original["W"].clone(),
                         last_spike_nonzero=True)
    def code(k,control):
        if control=="native":
            return entries[k]["x"][384:512]
        return role_product(entries[k]["x"][:64],null_basis if control=="scrambled" else basis,
                            control="intact" if control=="scrambled" else control)
    projectors={}
    state={}
    layouts=("intact","no-product","scrambled","native") if joint else ("intact","no-product","scrambled")
    for arm in layouts:
        learner=LocalProjector.resume(loop,original["statistics"])
        learner.retract(torch.stack([entries[k]["x"] for k in cold]),[entries[k]["target"] for k in cold])
        for k in teaching:
            row=entries[k]
            loop.last_features=row["x"].clone()
            loop.last_features[384:512]=code(k,arm)
            require(learner.observe(loop,row["target"]),"Missing teaching evidence")
        state[arm]=learner.state_dict()
        if joint:
            learner.commit(loop)
            w=loop.w_projector.clone()
            torch.testing.assert_close(restricted(w,state[arm]),w,rtol=1.e-5,atol=1.e-6)
        else:
            w=restricted(original["W"],state[arm])
        projectors[arm]=w
        voice.record(stage="fit",arm=arm,hash=voice.fingerprint(w),counts=learner.counts.tolist(),
                     changed_norm=float((w-original["W"]).norm()))
    cfg=dict(original["cfg"],onset_code="role-product")
    data={k:v for k,v in original.items() if k!="statistics"}
    data.update(cfg=cfg,W=projectors["intact"],architecture_id=SLL.ROLE_PRODUCT,role_basis=basis)
    if joint:
        data["statistics"]=state["intact"]
        native=dict(original,W=projectors["native"],statistics=state["native"])
        with (folder/f"joint_native{n}.pt").open("xb") as file:
            torch.save(native,file)
    with (folder/f"{'joint' if joint else 'product'}{n}.pt").open("xb") as file:
        torch.save(data,file)
    # First contact with held-out activities occurs after serialization.
    parents={r["key"]:r["parent"] for r in select(records,"paired")}
    cohort=[dict(r,parent=parents[k.split("_",1)[1]]) for k,r in obs.items()
            if k.startswith(("source_","donor_"))]
    grouped=history_pairs(cohort)
    require(len(grouped)==32 and not ({r["prompt"] for r in cohort}&{obs[k]["prompt"] for k in teaching}),
            "Contaminated or incomplete held-out")
    for r in cohort:
        collect(r["tag"])
    src,alt,other=zip(*grouped)
    for arm,ctrl in [(k,k) for k in layouts]+[("reverse","reverse"),("lesion","no-product"),("zero","intact")]:
        w=projectors.get(arm,projectors["intact"])
        vectors={k:code(k,ctrl) for k in entries}
        if arm=="zero":
            vectors={k:torch.zeros_like(v) for k,v in vectors.items()}
        voice.record(stage="geometry",arm=arm,**geometry(vectors,src,alt,other))
        measure(arm,w,vectors,entries,src,alt,original["ids"])
    voice.record(stage="checked",seed=n,ids=original["ids"])


if __name__=="__main__":
    if sys.argv[3:] not in ([],["--joint"]):
        raise SystemExit("Expected a folder, a seed, and optionally --joint")
    main(Path(sys.argv[1]),int(sys.argv[2]),joint=sys.argv[3:]==["--joint"])
