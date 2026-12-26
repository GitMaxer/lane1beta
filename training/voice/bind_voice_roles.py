"""Induce prompt-only roles on training views, then test continuous free speech.

Run with limited_run.py. No fitting of the projector, token set or memory.
"""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
import argparse
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from check_voice_role_transfer import blocks, new_blocks
from probe_voice_delivery import parent_id


def trials(rows):
    inverse = new_blocks(rows)["reverse_construction"]
    direct = blocks(rows)["dialogue"]
    def novel(block):
        return [(p.replace("Today","Yesterday").replace("book","gift"), a) for p,a in block]
    def short(block):
        return [(p.removeprefix("Today ").replace("book","letter"), a) for p,a in block]
    return {"inverse":(inverse,direct), "inverse_new":(novel(inverse),novel(direct)),
            "inverse_short":(short(inverse),short(direct)), "direct":(direct,direct)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("save",type=Path)
    args = parser.parse_args()
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    from ziwago.cognition.language import query_preparation as qp
    from ziwago.cognition.language.role_alignment import fit_alignment
    torch.set_grad_enabled(False)
    data = torch.load(args.model,map_location="cpu",weights_only=True)
    cfg = data["cfg"]
    if cfg["query_preparation_mode"] != "phase" or "alignment" in data["phase_map"]:
        raise ValueError("Expected unbound phase profile")
    core = voice.build(cfg)
    rows = voice.read((Path(__file__).resolve().parents[2] / "tools" / "voice_role_crossed.json"))
    parallel = voice.read((Path(__file__).resolve().parents[2] / "tools" / "voice_role_parallel.json"))
    train = {r["prompt"].split(". ")[0]+"." for r in rows if r["split"]=="train"}
    if ({r["event"] for r in parallel}!=train or len(parallel)!=len(train)
            or any(set(r)!={"event","paraphrase"} for r in parallel)):
        raise ValueError("Wrong parallel split")
    alignment = fit_alignment([(core.encode_text(r["event"]),core.encode_text(r["paraphrase"]))
                               for r in parallel])
    phase = qp.validate_phase_map(dict(data["phase_map"],alignment=alignment))
    with args.save.open("xb") as f:
        torch.save(dict(data,phase_map=phase), f)
    fitted = torch.load(args.save,map_location="cpu",weights_only=True)
    wrong = deepcopy(alignment)
    wrong["permutation"].reverse()
    if wrong == alignment:
        raise ValueError("Need a real role permutation control")
    variants = {"off":data, "aligned":fitted,
                "swapped":dict(data,phase_map=dict(phase,alignment=wrong))}
    voice.record(stage="spec",cfg=cfg,alignment=alignment,examples=len(parallel),
                 ids=data["ids"],tokenizer=core.tokenizer_sha256,
                 active=torch.where(phase["rms"]>0)[0].tolist())

    original = qp.prepare_ordered_residual_input
    taps = []
    def observe(*a, **kw):
        raw, report = original(*a,**kw)
        taps.append(dict(original=report["prompt_ids"], sensory=report["sensory_ids"],
                         offset=report["phase_shift"], pole=voice.fingerprint(a[2]),
                         ordered=voice.fingerprint(raw)))
        return raw,report

    parent = parent_id(core)
    loop = core.spiking_language_loop
    for arm,profile in variants.items():
        voice.restore(core,profile,"native")
        if parent_id(core) != parent:
            raise RuntimeError("Reload drift")
        for condition,(pairs,direct) in trials(rows).items():
            if condition=="direct" and arm=="swapped":
                continue
            with core.evaluation_context(), patch.object(qp,"prepare_ordered_residual_input",observe):
                for i,((prompt,answer),(control,_)) in enumerate(zip(pairs,direct,strict=True)):
                    taps.clear()
                    result = voice.generate(core,prompt,cfg,8,continuous=True)
                    if len(taps)!=1 or taps[0]["original"]!=core.encode_text(prompt):
                        raise RuntimeError("Wrong number or source of sensory inputs")
                    tap = taps[0]
                    target = core.encode_text(answer)+[core.eos_token_id]
                    voice.record(stage="binding",arm=arm,condition=condition,index=i,
                        expected=answer,first=result["ids"][:1]==target[:1],
                        exact=result["ids"]==target,trace=tap,
                        aligned=tap["sensory"]==core.encode_text(control),**result)
            if (parent!=parent_id(core) or not torch.equal(loop.w_projector,data["W"])
                    or list(loop.token_ids)!=list(data["ids"]) or voice.frozen(core)!=data["frozen"]
                    or not all(torch.equal(getattr(core.dendritic_plateau_readout,k),data["memory"][k])
                               for k in voice.BANK)):
                raise RuntimeError("Mutable parent, memory or decoder")
    voice.restore(core,data,"native")
    if "alignment" in core.voice_phase_map:
        raise RuntimeError("Alignment leaked to older profile")
    voice.record(stage="checked",parent=parent,frozen=data["frozen"],projector=voice.fingerprint(data["W"]))


if __name__=="__main__":
    main()
