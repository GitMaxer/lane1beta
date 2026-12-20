"""Evaluate role-local length alignment without refitting W."""
from pathlib import Path
import sys
import argparse
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from learn_voice_spans import corpus
from probe_voice_delivery import parent_id


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile",type=Path)
    parser.add_argument("save",type=Path)
    args=parser.parse_args()
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    from ziwago.cognition.language import query_preparation as qp
    from ziwago.cognition.language.role_alignment import fit_span_widths
    torch.set_grad_enabled(False)
    old=torch.load(args.profile,map_location="cpu",weights_only=True)
    cfg=old["cfg"]
    core=voice.build(cfg)
    train,_,cases=corpus(voice.read(Path(__file__).with_name("voice_role_crossed.json")))
    widths=fit_span_widths([core.encode_text(p) for p,a in train],old["phase_map"]["span_maps"])
    profile=dict(old,phase_map=qp.validate_phase_map(dict(old["phase_map"],span_widths=widths)))
    with args.save.open("xb") as f:
        torch.save(profile,f)
    new=torch.load(args.save,map_location="cpu",weights_only=True)
    voice.record(stage="spec",widths=widths,seed=cfg["seed"],ids=old["ids"])
    original=qp.prepare_ordered_residual_input
    taps=[]
    def tap(*a,**kw):
        raw,info=original(*a,**kw)
        taps.append(dict(sensory=info["sensory_ids"],length=info["phase_input_length"],
                         offset=info["phase_shift"],ordered=voice.fingerprint(raw)))
        return raw,info
    parent=parent_id(core)
    for condition,item in (("long","green bag"),("new","small red box")):
        for arm,data in (("reference",old),("pooled",new)):
            if condition=="long" and arm=="reference":
                continue  # the original log already contains this exact stream
            voice.restore(core,data,"native")
            with core.evaluation_context(),patch.object(qp,"prepare_ordered_residual_input",tap):
                for i,row in enumerate(cases):
                    direct,p=(s.replace("green bag",item) for s in row["long"])
                    taps.clear()
                    result=voice.generate(core,p,cfg,8,continuous=True)
                    trace,=taps
                    gold=core.encode_text(row["answer"])+[core.eos_token_id]
                    voice.record(stage="width",arm=arm,item=condition,index=i,expected=row["answer"],
                                 full=result["ids"]==gold,first=result["ids"][:1]==gold[:1],
                                 aligned=trace["sensory"]==core.encode_text(direct),trace=trace,**result)
            if (parent!=parent_id(core) or voice.frozen(core)!=old["frozen"]
                    or not torch.equal(core.spiking_language_loop.w_projector,old["W"])):
                raise RuntimeError("Parent or weights changed")
    voice.record(stage="checked",seed=cfg["seed"],parent=parent,projector=voice.fingerprint(old["W"]))


if __name__=="__main__":
    main()
