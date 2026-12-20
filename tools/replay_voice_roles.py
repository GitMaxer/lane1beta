"""Exact first-decision replay and train-only local projector substitution.

Invoke via limited_run. No new cortical ticks are run. The old 64:128
history block, the subsequent teacher trajectory and every target are fixed.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from probe_voice_roles import view


@dataclass(frozen=True)
class Packet:
    tick_id: int
    spikes_by_zone: object
    mesh_activity: object
    mesh_final_source: object
    zone_afferents: object


def swap_support(frames, other):
    """Match the other stimulus's winner addresses, per zone, on own event tick.

    Keep winner amplitudes and zone IDs, with stable rank pairing. Nonwinner
    positions undergo the complementary permutation. No match is imputed.
    """
    import torch
    a,b=frames[-1],other[-1]
    src=a.mesh_final_source[0]
    dst=b.mesh_final_source[0]
    perm=torch.empty_like(src, dtype=torch.long)
    for zone in range(len(a.zone_afferents)):
        x=(src==zone).nonzero().flatten()
        y=(dst==zone).nonzero().flatten()
        if x.numel()!=y.numel():
            return None
        perm[y]=x
    if torch.equal(src,dst):
        return None
    # Leave all non-winners in place where possible.
    common=(dst<0)&(src<0)
    perm[common]=common.nonzero().flatten()
    perm[(dst<0)&~common]=((src<0)&~common).nonzero().flatten()
    if not torch.equal(perm.sort().values,torch.arange(src.numel())):
        raise ValueError("Non-bijective address mapping")
    return frames[:-1]+(replace(a,mesh_activity=a.mesh_activity[:,perm],
                                 mesh_final_source=a.mesh_final_source[:,perm]),)


def swap_delay(frames,other):
    """Shift the onset relative to the single winning frame at SLL readout."""
    import torch
    if len(frames)==len(other):
        return None
    delta=len(other)-len(frames)
    if delta<0:
        return frames[-len(other):]
    a=frames[0]
    zeros=dict(mesh_final_source=torch.full_like(a.mesh_final_source,-1),
               mesh_activity=torch.zeros_like(a.mesh_activity),
               spikes_by_zone=torch.zeros_like(a.spikes_by_zone),
               zone_afferents=torch.zeros_like(a.zone_afferents))
    return tuple(replace(a,tick_id=a.tick_id-i,**zeros)
                 for i in range(delta,0,-1))+frames


def packets(data):
    # The archived physical tensors keep their singleton batch axes.
    if (data["ff"].ndim!=4 or data["ff"].shape[2:]!=(1,64)
            or data["raster"].shape[:3]!=data["ff"].shape[:3]
            or data["mesh"].ndim!=3 or data["mesh"].shape[1]!=1
            or data["source"].shape!=data["mesh"].shape):
        raise ValueError("Invalid zone or Mesh batch dimensions in archive")
    return tuple(Packet(int(t),s,m,a,f)
                 for t,s,m,a,f in zip(data["tick"], data["raster"], data["mesh"],
                                      data["source"], data["ff"], strict=True))


def feature(loop,frames):
    out=SimpleNamespace(zone_event_frames=frames,language_onset=True)
    return loop.cortical_features(out)


def evaluate(x,w,target,foil):
    scores=x@w
    return dict(correct=bool(int(scores.argmax())==target), winner=int(scores.argmax()),
                margin=float(scores[target]-scores[foil]), nll=float(-scores.log_softmax(0)[target]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stem",type=Path)
    parser.add_argument("--save",action="store_true")
    args=parser.parse_args()
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
    from ziwago.cognition.language.local_projector import LocalProjector

    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    base=args.stem
    folder=base.with_name(base.name+"_frames")
    data=torch.load(base.with_suffix(".pt"),map_location="cpu",weights_only=True)
    logs=[json.loads(line) for line in base.with_suffix(".log").read_text(
        encoding="utf-8").splitlines() if line.startswith("{")]
    if logs[-1]["stage"]!="checked" or logs[-1]["projector"]!=voice.fingerprint(data["W"]):
        raise ValueError("Missing or incompatible model audit")
    rows=[r for r in logs if r["stage"]=="free"]
    train=[i for i,r in enumerate(rows) if r["split"]=="train"]
    lessons=[r for r in logs if r["stage"]=="capture"]
    if len(rows)!=logs[0]["all_rows"] or len(train)!=logs[0]["train"]:
        raise ValueError("Incomplete series")
    saved=[]
    items=[]
    for i,r in enumerate(rows):
        with np.load(folder/f"{i:03d}.npz",allow_pickle=False) as z:
            fields={k:torch.from_numpy(z[k]) for k in z.files}
        if fields["tick"].tolist()!=r["first"]["ticks"] or any(
                voice.fingerprint(fields[k])!=h for k,h in r["first"]["hashes"].items()):
            raise ValueError("Physical packet hash mismatch")
        if (fields["source"][:-1]>=0).any() or not (fields["source"][-1]>=0).any():
            raise ValueError("Requires one terminal event frame")
        saved.append(fields["features"])
        items.append(packets(fields))
    for i,r in zip(train,lessons,strict=True):
        if (r["prompt"]!=rows[i]["prompt"] or r["trace"][0]["target"]!=rows[i]["first"]["target"]
                or r["trace"][0]["vector"]!=voice.fingerprint(saved[i])):
            raise ValueError("Cannot retract a mismatched teacher state")
    with np.load(folder/"layout.npz",allow_pickle=False) as z:
        E,T=torch.from_numpy(z["E"]),torch.from_numpy(z["T"])
        if not torch.equal(torch.from_numpy(z["W"]),data["W"]) or z["ids"].tolist()!=data["ids"]:
            raise ValueError("Different token vocabulary or W")
    moe=SimpleNamespace(n_in=64,neurons_per_column=data["cfg"]["width"],
                        n_columns=data["cfg"]["columns"])
    for code in ("native","unit-population","source-clock"):
        loop=CoincidenceLanguageLoop(moe)
        loop.select_onset_code(code)
        loop.mesh_vector_encoder,loop.temporal_encoder=E,T
        loop.ensure_tokens(data["ids"])
        learner=LocalProjector.resume(loop,data["statistics"])
        learner.retract(torch.stack([saved[i] for i in train]),
                        [r["trace"][0]["target"] for r in lessons])
        # Training sees only the original training frames and targets.
        for i,r in zip(train,lessons,strict=True):
            loop.last_features=feature(loop,items[i])
            if not learner.observe(loop,r["trace"][0]["target"]):
                raise ValueError("Teacher event lost")
        learner.commit(loop)
        if code=="native":
            torch.testing.assert_close(loop.w_projector,data["W"],atol=1e-6,rtol=1e-5)
        elif args.save:
            result=dict(data,architecture_id=loop.architecture_id, W=loop.w_projector.clone(),
                        cfg=dict(data["cfg"],onset_code=code),statistics=learner.state_dict())
            with base.with_name(f"{base.name}_{code}.pt").open("xb") as file:
                torch.save(result,file)
        voice.record(stage="fit",code=code,trained=len(train),W=voice.fingerprint(loop.w_projector),
                     max_dW=float((loop.w_projector-data["W"]).abs().max()))
        for i,(r,frames) in enumerate(zip(rows,items,strict=True)):
            mate,=[j for j,s in enumerate(rows) if j!=i and s["pair"]==r["pair"]]
            t=loop.token_to_col[r["first"]["target"]]
            f=loop.token_to_col[r["first"]["foil"]]
            x=feature(loop,frames)
            if code=="native":
                torch.testing.assert_close(x,saved[i],atol=0,rtol=0)
            if not torch.equal(x[:384],saved[i][:384]) or not torch.equal(x[512:],saved[i][512:]):
                raise ValueError("Intervention escaped population block")
            metrics={"self":evaluate(x,loop.w_projector,t,f)}
            for name,obj in (("address_roll",view(frames,"addresses")),
                             ("swap_support",swap_support(frames,items[mate])),
                             ("swap_delay",swap_delay(frames,items[mate]))):
                if obj is None:
                    continue
                y=feature(loop,obj)
                # Isolate the population code. Do not change FF, history or rates.
                value=x.clone()
                value[384:512]=y[384:512]
                metrics[name]=evaluate(value,loop.w_projector,t,f)
            value=x.clone()
            value[384:512].zero_()
            metrics["without"]=evaluate(value,loop.w_projector,t,f)
            voice.record(stage="replay",code=code,pair=r["pair"],split=r["split"],
                         prompt=r["prompt"],expected=r["expected"],metrics=metrics)
    voice.record(stage="checked",seed=data["cfg"]["seed"],n=len(rows))


if __name__=="__main__":
    main()
