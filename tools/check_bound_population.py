"""Cross the calibrated role route with continuous and independent state."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from bind_voice_roles import trials
from probe_voice_delivery import parent_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile",type=Path)
    parser.add_argument("--reference",action="store_true",
                        help="Measure the original phase profile on the paired direct and inverse inputs")
    opt = parser.parse_args()
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_grad_enabled(False)
    data = torch.load(opt.profile,map_location="cpu",weights_only=True)
    cfg = data["cfg"]
    rows = voice.read(Path(__file__).with_name("voice_role_crossed.json"))
    archive = opt.profile.with_name(f"bind{cfg['seed']}.log")
    ref = {r["prompt"]:r for l in archive.read_text(encoding="utf-8").splitlines()
           if l.startswith('{"stage": "binding"') and (r:=json.loads(l))["arm"]=="aligned"
           and r["condition"]=="inverse"}
    pairs, canonical = trials(rows)["inverse"]
    if set(ref)!={p for p,a in pairs}:
        raise ValueError("Missing continuous comparison")
    if opt.reference:
        calibration = dict(data["phase_map"])
        del calibration["alignment"]
        data = dict(data, phase_map=calibration)
    core = voice.build(cfg)
    voice.restore(core,data,"native")
    parent = parent_id(core)
    loop = core.spiking_language_loop
    original = loop.cortical_features
    evidence = []

    def capture(out,*a,**kw):
        features = original(out,*a,**kw)
        if out.language_onset:
            frames = out.zone_event_frames
            raster = torch.stack([f.spikes_by_zone for f in frames])
            evidence.append(dict(
                fired=raster.ne(0).any(0).nonzero().tolist(),
                raster=voice.fingerprint(raster), features=voice.fingerprint(features),
                afferent=voice.fingerprint(frames[0].zone_afferents),
                tick_count=len(frames), source=voice.fingerprint(
                    torch.stack([f.mesh_final_source for f in frames]))))
        return features

    arms = ("inverse_phase","direct_phase") if opt.reference else ("stream","reversed","independent")
    for arm in arms:
        questions = canonical if arm=="direct_phase" else pairs
        order=list(range(len(pairs)))
        if arm=="reversed":
            order.reverse()
        isolated=arm=="independent" or opt.reference
        with nullcontext() if isolated else core.evaluation_context():
            for j in order:
                p,a = questions[j]
                evidence.clear()
                with core.evaluation_context() if isolated else nullcontext():
                    with patch.object(loop,"cortical_features",capture):
                        result = voice.generate(core,p,cfg,8,continuous=True)
                if arm=="stream" and any(result[k]!=ref[p][k] for k in ("ids","ticks","spikes","poles")):
                    raise RuntimeError("Tap changed reference trajectory")
                if not evidence or evidence[-1]["tick_count"]!=result["ticks"][0]:
                    raise RuntimeError("Incomplete onset coverage")
                gold=core.encode_text(a)+[core.eos_token_id]
                voice.record(stage="onset",arm=arm,index=j,exact=result["ids"]==gold,
                             expected=a,observations=len(evidence),onset=evidence[-1],**result)
        if (parent!=parent_id(core) or voice.frozen(core)!=data["frozen"]
                or not torch.equal(loop.w_projector,data["W"])):
            raise RuntimeError("Parent or weights changed")
    voice.record(stage="checked",parent=parent,frozen=data["frozen"],
                 projector=voice.fingerprint(data["W"]))


if __name__=="__main__":
    main()
