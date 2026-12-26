"""Audit an autonomous replay decision before and after lexical expansion."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
from pathlib import Path
import sys
sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from voice_partner_fit import expanded_bank
from voice_selective_fit import read
from rescore_population_credit import require,select,load


def episodes(prior,n):
    from voice_relation_axis import active_bank
    from ziwago.cognition.language.focus_consolidation import PairedEvent
    original=active_bank(prior.parent/"voice_selective_memory",n)
    for stage,tape in (("grow","events_native"),("teach","events_native_send")):
        rows=read(prior,tape,n)
        keep=select(load(prior,f"{stage}{n}"),"support")[0]["matched"]
        original.extend(rows[i] for i in keep)
    bank=list(expanded_bank(prior,n))
    for event,a,b in zip(original,bank[::2],bank[1::2],strict=True):
        require(event["targets"]==[a[1],b[1]] and event["pair"]==[a[1][0],b[1][0]],
                "Teaching identity or order changed")
        yield PairedEvent(event["uid"],*event["pair"],(a,b))


def execute(d,n):
    import torch
    from ziwago.cognition.language.focus_consolidation import consolidate_focus
    prior=d.parent/"voice_partner_trace"
    bank=list(episodes(prior,n))
    for arm in ("trace","remember","retimed"):
        base=read(prior,arm,n)
        retained={uid for uid,_,commit,mask in base["experience"]["receipts"] if commit and all(mask)}
        part=[event for event in bank if event.uid in retained]
        digest=voice.fingerprint(base["W"],base["statistics"]["gram"],base["role_basis"]["axis"])
        result,report=consolidate_focus(base,part)
        require(digest==voice.fingerprint(base["W"],base["statistics"]["gram"],base["role_basis"]["axis"]),
                "Modified live parent")
        require(result["experience"]==base["experience"] and result["ids"]==base["ids"]
                and torch.equal(result["partner_gate"],base["partner_gate"])
                and torch.equal(result["statistics"]["counts"],base["statistics"]["counts"]),
                "Replay changed support")
        voice.record(stage="review",seed=n,profile=arm,**report)
        repeated,again=consolidate_focus(result,part)
        require(not again["accepted"] and repeated is result,"Duplicated learning")
        voice.record(stage="confirmed",seed=n,profile=arm,W=voice.fingerprint(result["W"]),
                     second_decision=again,unchanged_parent=digest)
        if arm=="retimed":
            # The decision is complete prior to any reference or test comparison.
            with (d/f"consolidated{n}.pt").open("xb") as file:
                torch.save(result,file)
            saved=read(d,"consolidated",n)
            require(torch.equal(saved["W"],result["W"]) and saved["experience"]==base["experience"],
                    "Consolidation save drift")
            voice.record(stage="saved",seed=n,updated=report["accepted"],W=voice.fingerprint(saved["W"]))
    corrupt=list(bank)
    from dataclasses import replace
    first,second=corrupt[0].observations
    x,*rest=first
    x=x.clone()
    x[0,0]=x[0,0]+1
    corrupt[0]=replace(corrupt[0],observations=((x,*rest),second))
    try:
        consolidate_focus(base,corrupt)
    except ValueError as exc:
        require("statistics" in str(exc),"Wrong corruption control")
        voice.record(stage="rejected_corrupt",seed=n,reason=str(exc))
    else:
        raise AssertionError("Corruption accepted")


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    for n in (42,43):
        execute(Path(sys.argv[1]),n)
