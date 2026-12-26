"""Paired sensory calibration on premises only. Audit the actual ordered input."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
import sys
from pathlib import Path
sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from voice_selective_fit import read
from voice_selective_data import mixed
from rescore_population_credit import load,require,select
from probe_voice_role_fork import marker


def parallel():
    # New input supervision. Names and object words from the teaching partition.
    # No question or output token is available to the calibration.
    for when in ("Today", "Yesterday"):
        yield [(f"{when} {a} lent {b} a {obj}.", f"{when} {b} borrowed a {obj} from {a}.")
               for a,b,obj in [("Alice","Jack","brush"), ("Rose","Bob","drum"),
                               ("Carol","Jack","bowl"), ("David","Rose","sock")]]


def calibrate(encode,phase):
    from ziwago.cognition.language.role_alignment import fit_span_alignment,transport_event
    from ziwago.cognition.language.query_preparation import validate_phase_map
    maps=list(phase["span_maps"])
    pairs=[]
    for group in parallel():
        batch=[(encode(a),encode(b)) for a,b in group]
        maps.append(fit_span_alignment(batch))
        pairs.extend(batch)
    cal=validate_phase_map(dict(phase,span_maps=maps))
    for a,b in pairs:
        for form in (a,b):
            require(transport_event(form,maps,alignment=cal.get("alignment"))==a,"Ambiguous calibration")
    return cal


def width_groups():
    # Distinct lexical anchors for the two actions, common TRAIN span widths.
    # No test noun or question is used to infer span boundaries.
    for when in ("Today","Yesterday"):
        slots=[("Alice","Jack","book"),("Rose","Bob","map"),
               ("Carol","Jack","hat"),("David","Rose","pen")]
        yield [(f"{when} {a} lent {b} a {obj}.", f"{when} {b} borrowed a {obj} from {a}.")
               for a,b,obj in slots]
        yield [(f"{when} {a} gave {b} a {obj}.", f"{when} {b} received a {obj} from {a}.")
               for a,b,obj in slots]


def calibrate_width(encode,phase):
    """Closed-family control for the existing span-aware sensory path."""
    from ziwago.cognition.language.role_alignment import (
        fit_span_alignment,fit_span_widths,transport_event)
    from ziwago.cognition.language.query_preparation import validate_phase_map
    examples=[[(encode(a),encode(b)) for a,b in batch] for batch in width_groups()]
    maps=[fit_span_alignment(batch) for batch in examples]
    widths=fit_span_widths([a for group in examples for a,_ in group],maps)
    for group in examples:
        for a,b in group:
            require(transport_event(b,maps)==a and transport_event(a,maps)==a,
                    "Unstable width calibration")
    return validate_phase_map(dict(center=phase["center"],rms=phase["rms"],
                                   span_maps=maps,span_widths=widths))


def run(d,n,arm,*,verify=False):
    import torch
    import numpy as np
    from ziwago.cognition.language.query_preparation import prepare_ordered_residual_input
    np.random.seed(n)
    base=read(d,"axis",n)
    cfg=base["cfg"]
    spec,=select(load(d,f"mixed_axis{n}"),"spec")
    require(cfg["seed"]==n and spec["projector"]==voice.fingerprint(base["W"]),"Parent changed")
    core=voice.build(cfg)
    voice.restore(core,base,"native")
    start=marker(core)
    require(start==spec["parent"],"State mismatch")
    old=base["phase_map"]
    new=(calibrate_width if arm=="width" else calibrate)(core.encode_text,old)
    active=[i for i,x in enumerate(old["rms"]) if x>0]
    voice.record(stage="spec",seed=n,source=spec["projector"],parent=start,active=active,
                 old=old["alignment"],maps=new["span_maps"],widths=new.get("span_widths"))
    # Isolate the ordered stream before transmission. Gold is used only for scoring.
    for group,batch in mixed():
        if not group.startswith("forward"):
            continue
        for prompt,answer in batch:
            ids=core.encode_text(prompt)
            native=core.compute_stimulus_vec64(ids)
            names=set(core.encode_text(s)[0] for s in answer[:-1].split()[::4])
            require(len(names)==2,"Invalid event")
            for key,phase in (("axis",old),(arm,new)):
                raw,meta=prepare_ordered_residual_input(core,prompt,native,token_ids=ids,phase=phase)
                shift=meta["phase_shift"]
                transported=meta["sensory_ids"]
                from ziwago.cognition.language.role_alignment import align_span_vectors
                vectors=torch.stack([core.get_vec64(t).to(native) for t in transported])
                if "span_widths" in phase:
                    vectors=align_span_vectors(transported,vectors,phase["span_maps"],phase["span_widths"])
                require(len(vectors)==meta["phase_input_length"],"Lost a span")
                sites=[]
                for i in active:
                    if 0<=i+shift<len(vectors):
                        hits={t for t in transported if torch.equal(vectors[i+shift],core.get_vec64(t).to(native))}
                        sites.append(next(iter(hits)) if len(hits)==1 else None)
                voice.record(stage="route",seed=n,arm=key,prompt=prompt,shift=shift,
                             changed=ids!=transported,matched=len(names.intersection(sites)),
                             sites=[core.decode_token(t) if t is not None else None for t in sites],
                             sensory=transported,phase_length=len(vectors),
                             ordered=voice.fingerprint(raw))
    require(start==marker(core) and torch.equal(core.spiking_language_loop.w_projector,base["W"])
            and voice.frozen(core)==base["frozen"],"Probe modified parent")
    result=dict(base,phase_map=new)
    if not verify:
        with (d/f"{arm}{n}.pt").open("xb") as f:
            torch.save(result,f)
    saved=read(d,arm,n)
    require(saved.keys()==result.keys() and torch.equal(saved["W"],base["W"]) and
            saved["ids"]==base["ids"] and saved["cfg"]==base["cfg"] and
            saved["phase_map"].keys()==new.keys() and all(
                torch.equal(v,saved["phase_map"][k]) if isinstance(v,torch.Tensor)
                else v==saved["phase_map"][k] for k,v in new.items()),"Stored map mismatch")
    voice.record(stage="commit",seed=n,arm=arm,projector=voice.fingerprint(result["W"]),
                 maps=len(new["span_maps"]))
    voice.record(stage="checked",seed=n,arm=arm,verify=verify,parent=start)


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    arm=sys.argv[3] if len(sys.argv)>3 else "phase"
    require(arm in ("phase","width"),"Invalid phase experiment")
    require(sys.argv[4:] in ([],["--verify"]),"Unknown option")
    run(Path(sys.argv[1]),int(sys.argv[2]),arm,verify=bool(sys.argv[4:]))
