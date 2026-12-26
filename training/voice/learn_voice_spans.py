"""Two transfer relations, compound names, no position masks. Use limited_run."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from probe_voice_delivery import parent_id
from check_voice_role_transfer import blocks

RELATIONS = (("sent","received"),("sold","bought"))
PEOPLE = dict(Alice="Alice White", Bob="Bob Green", Carol="Carol Brown", David="David Black")


def event(relation,src,dst,obj):
    act,rev=relation
    return (f"Today {src} {act} a {obj} to {dst}.",
            f"Today {dst} {rev} a {obj} from {src}.")


def corpus(rows):
    # The locked split defines the unordered participant pairs. No held-out
    # pair or question is used when learning a correspondence.
    train,calibration=[],[]
    for rel in RELATIONS:
        lessons=[]
        for r in rows:
            if r["split"]!="train":
                continue
            _,src,_,dst,*_=r["prompt"].split()
            if "Who gave" in r["prompt"]:
                item=("book","red pen","bag","blue box")[len(lessons)%4]
                lessons.append(event(rel,PEOPLE[src],PEOPLE[dst],item))
            role=int("Who received" in r["prompt"])
            p=event(rel,PEOPLE[src],PEOPLE[dst],"book")[0]+f" Who {rel[role]} the book?"
            train.append((p,PEOPLE[r["answer"][:-1]]+"."))
        calibration.append(lessons)
    test=[]
    for p,a in blocks(rows)["dialogue"]:
        _,src,_,dst,*_=p.split()
        role=int("Who received" in p)
        for rel in RELATIONS:
            example=dict(relation=rel[0],role=role,answer=PEOPLE[a[:-1]]+".")
            for label,item in (("single","book"),("long","green bag")):
                direct,inv=event(rel,PEOPLE[src],PEOPLE[dst],item)
                suffix=f" Who {rel[role]} the {item}?"
                example[label]=(direct+suffix,inv+suffix)
            test.append(example)
    return train,calibration,test


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--save",type=Path,required=True)
    args=parser.parse_args()
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    from ziwago.cognition.language import query_preparation as qp
    from ziwago.cognition.language.role_alignment import fit_span_alignment,transport_event
    torch.set_grad_enabled(False)
    train,calibration,test=corpus(voice.read((Path(__file__).resolve().parents[2] / "tools" / "voice_role_crossed.json")))
    cfg=dict(seed=args.seed,width=256,columns=2,first_event=True,recovery=6,
             representation="coincidence",address="word-on-empty-v1",query_preparation_mode="phase")
    core=voice.build(cfg)
    maps=[fit_span_alignment([(core.encode_text(p),core.encode_text(q)) for p,q in group])
          for group in calibration]
    phase=qp.fit_phase_map(core,[p for p,a in train])
    state=qp.validate_phase_map(dict(phase,span_maps=maps))
    if any(transport_event(core.encode_text(p),maps)!=core.encode_text(p) for p,a in train):
        raise ValueError("An alignment rewrote a reference event")
    voice.record(stage="spec",cfg=cfg,maps=maps,train=len(train),
                 calibration=[len(g) for g in calibration],active=torch.where(state["rms"]>0)[0].tolist(),
                 targets={a:core.encode_text(a) for p,a in train},tokenizer=core.tokenizer_sha256)
    trained=voice.fit(core,cfg,train)
    bound=dict(trained,phase_map=state)
    with args.save.open("xb") as f:
        torch.save(bound,f)
    bound=torch.load(args.save,map_location="cpu",weights_only=True)
    parent=parent_id(core)
    loop=core.spiking_language_loop
    original=qp.prepare_ordered_residual_input
    taps=[]
    def tap(*a,**kw):
        raw,info=original(*a,**kw)
        taps.append(dict(original=info["prompt_ids"],sensory=info["sensory_ids"],
                         offset=info["phase_shift"],ordered=voice.fingerprint(raw)))
        return raw,info
    for arm,profile in (("base",trained),("bound",bound)):
        voice.restore(core,profile,"native")
        for size in ("single","long"):
            for form in (("direct","inverse") if arm=="bound" else ("inverse",)):
                with core.evaluation_context(),patch.object(qp,"prepare_ordered_residual_input",tap):
                    for i,row in enumerate(test):
                        direct,inv=row[size]
                        p=direct if form=="direct" else inv
                        taps.clear()
                        result=voice.generate(core,p,cfg,8,continuous=True)
                        trace,=taps
                        if trace["original"]!=core.encode_text(p):
                            raise RuntimeError("Raw prompt changed")
                        gold=core.encode_text(row["answer"])+[core.eos_token_id]
                        voice.record(stage="span",arm=arm,size=size,form=form,index=i,
                                relation=row["relation"],role=row["role"],expected=row["answer"],
                                gold=gold,trace=trace,aligned=trace["sensory"]==core.encode_text(direct),
                                first=result["ids"][:1]==gold[:1],full=result["ids"]==gold,**result)
                if parent_id(core)!=parent or not torch.equal(loop.w_projector,trained["W"]):
                    raise RuntimeError("Branch drift")
    if (voice.frozen(core)!=trained["frozen"] or list(loop.token_ids)!=trained["ids"]
            or not all(torch.equal(getattr(core.dendritic_plateau_readout,k),trained["memory"][k])
                       for k in voice.BANK)):
        raise ValueError("Memory or vocabulary changed")
    voice.record(stage="checked",seed=cfg["seed"],parent=parent,frozen=trained["frozen"],
                 projector=voice.fingerprint(trained["W"]),ids=trained["ids"])


if __name__=="__main__":
    main()
