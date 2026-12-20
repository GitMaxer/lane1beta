"""Paired first-decision interventions and wording transfer on a restored profile.

The experiment never injects a counterfactual prediction into the stream.
One unrestricted decoder generates every free continuation.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import os
import sys
from unittest.mock import patch


def new_surface(prompt, condition):
    """Make evaluation stimuli only. The language loop sees ordinary text."""
    fact, split, question = prompt.partition(". Who ")
    if not split or fact.count(" received a book from ") != 1:
        raise ValueError("Expected the held-out inverse form")
    if condition in ("object","transfer"):
        fact = fact.replace("a book", "a package" if condition=="object" else "a letter")
    elif condition == "wording":
        question = {"sent it and to whom?": "is the sender, followed by the recipient?",
                    "received it and from whom?": "is the recipient, followed by the sender?"}[question]
    elif condition in ("question","combined"):
        if condition=="combined":
            fact=fact.replace("a book","a ticket")
        question = {"sent it and to whom?": "was the sender and who was the recipient?",
                    "received it and from whom?": "was the recipient and who was the sender?"}[question]
    elif condition != "original":
        raise ValueError("Unknown surface condition")
    return fact + split + question


def intervene(loop):
    """Change one population at fixed W, activations, history and event gate."""
    from ziwago.cognition.language.role_product import role_product
    x = loop.last_features
    if not loop.last_spike_nonzero:
        return {}
    if x.shape != (516,) or loop.architecture_id != loop.ROLE_PRODUCT:
        raise ValueError("Expected a calibrated role-product onset")
    choices = {}
    for mode in ("intact", "reverse", "no-product"):
        z = x.clone()
        z[384:512] = role_product(x[:64], loop.role_basis, control=mode)
        if mode == "intact" and not z.equal(x):
            raise ValueError("Onset reconstruction mismatch")
        if mode == "reverse" and not z[384:448].equal(x[384:448]):
            raise ValueError("Changed the event term during reversal")
        scores = z @ loop.w_projector
        choices[mode] = loop.token_ids[int(scores.topk(1).indices[0])]
    return choices


def generate(core, io, cfg, prompt):
    loop = core.spiking_language_loop
    step = loop.step
    starts = []

    def probe(*args, **kw):
        scores, out = step(*args, **kw)
        if out.language_onset:
            starts.append(intervene(loop))
        return scores, out

    with patch.object(loop, "step", probe):
        result = io.voice.generate(core, prompt, cfg, 7, continuous=True)
    if len(starts) != 1 or (starts[0] and [starts[0]["intact"]] != result["ids"][:1]):
        raise ValueError("Measured the wrong decision")
    return dict(**result, choices=starts[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--conditions",nargs="+",choices=("original","object","transfer","question","wording","combined"),
                        default=("original","object","question"))
    parser.add_argument("--context-pairs",type=Path,help="TRAIN event inputs, two views per line of the JSON array")
    parser.add_argument("--question-pairs",type=Path,help="TRAIN questions with corresponding rewordings")
    parser.add_argument("--publish",type=Path,help="Separate inference profile with learned shared coordinates")
    args = parser.parse_args()
    if ((int(bool(args.context_pairs))+int(bool(args.question_pairs)))!=int(bool(args.publish))
            or (args.publish and args.publish.exists())):
        parser.error("Provide a new --publish path with one sensory calibration")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import scalable_learning as io
    if os.name == "nt":
        io.verify_job()
    import torch
    torch.set_grad_enabled(False)
    data = io.load(args.model)
    cfg = data["cfg"]
    rows = io.voice.read(args.data)
    core = io.voice.build(cfg)
    from ziwago.cognition.language.role_alignment import fit_context_sites,paired_query
    if args.context_pairs:
        pairs = [(core.encode_text(a),core.encode_text(b)) for a,b in io.voice.read(args.context_pairs)]
        phase=data["phase_map"]
        sites=fit_context_sites(phase["alignment"],pairs)
        data=dict(data,phase_map=dict(phase,context_sites=sites),calibration=io.digest(args.context_pairs),
                  parent_model=io.digest(args.model))
    if args.question_pairs:
        from ziwago.cognition.language.role_alignment import fit_question_order
        stimuli=io.voice.read(args.question_pairs)
        pairs=[(core.encode_text(a),core.encode_text(b)) for a,b in stimuli["paired"]]
        fitted=fit_question_order(core,[core.encode_text(q) for q in stimuli["reference"]],pairs)
        sites=fitted["anchors"]
        data=dict(data,phase_map=dict(data["phase_map"],question_order=fitted),
                  calibration=io.digest(args.question_pairs),parent_model=io.digest(args.model))
    io.voice.restore(core, data, "native")
    if args.publish:
        io.atomic(args.publish,data)
        io.voice.record(stage="calibration",pairs=len(pairs),sites=sites,source=data["calibration"],
                        model=io.digest(args.publish),parent=io.digest(args.model))
    start = core.chemistry.tick
    for condition in args.conditions:
        # Rewind before each cohort, carry the organism across its 32 prompts.
        with core.evaluation_context():
            for i, (prompt, answer) in enumerate(rows):
                stimulus=new_surface(prompt, condition)
                ids=core.encode_text(stimulus)
                aligned=paired_query(ids,core.voice_phase_map)
                r = generate(core, io, cfg, stimulus)
                gold = core.encode_text(answer) + [core.eos_token_id]
                io.voice.record(stage="trial", index=i, condition=condition, **r, gold=gold,
                                transported=aligned!=ids, sensory=core.decode_tokens(aligned),
                                expected=answer, exact=gold == r["ids"])
        if (core.chemistry.tick != start or io.voice.frozen(core) != data["frozen"]
                or io.voice.fingerprint(core.spiking_language_loop.w_projector) != data["projector_sha"]):
            raise ValueError("Missing rollback")
    io.voice.record(stage="complete", model=io.digest(args.publish or args.model), data=io.digest(args.data))


if __name__ == "__main__":
    main()
