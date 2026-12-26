"""Calibrate selected CA3 rows from labelled cue contrasts, then update only SLL W."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice


def calibrate(core, data, lessons, *, bind_context=False):
    from ziwago.cognition.language.contrast_memory import ContrastMemory
    if data["cfg"].get("query_preparation_mode", "native") != "native":
        raise ValueError("Contrast transmission requires native query preparation")
    bank = data["memory"]["w_ca3_attractors"]
    rows, responses = [], {}
    for familiar, alternatives, feedback in lessons:
        ids = core.encode_text(familiar)
        key = core.compute_stimulus_vec64(core.clause_content_ids(ids) or ids)
        owners = (key == bank).all(dim=1).nonzero().flatten().tolist()
        if len(owners) != 1:
            raise ValueError(f"Expected one exact stored cue for {familiar!r}")
        owner, = owners
        for alt in alternatives:
            if (not feedback.strip() or responses.setdefault(alt, feedback) != feedback):
                raise ValueError("Missing or conflicting supervision")
            sensory = core.compute_stimulus_vec64(core.encode_text(alt))
            rows.append((owner, familiar, alt, sensory))
    memory = ContrastMemory.fit(bank, rows, bind_context=bind_context)
    if data["format"] == "mesh-voice-3":
        prior = ContrastMemory.restore(bank, data["contrast"])
        memory = prior.extend(bank, memory)
        voice.record(stage="extend", previous=sorted(prior.rows),
                     added=sorted(set(memory.rows) - set(prior.rows)))
    # Never bind a teacher's correction to some unrelated memory retrieved
    # by the organism. Record every such gap in training coverage.
    pairs = []
    for alt, feedback in responses.items():
        with core.evaluation_context():
            poles = core.compute_clause_attractor_poles(
                alt, role_filler_bindings=core.role_filler_binder.extract_slot_bindings(alt))
            selected = core.last_selected_ca3_pole_indices
            report = {}
            eligible = False
            if len(selected) == len(poles) == 1:
                _, report = memory.transmit(selected[0], alt, poles[0])
                activated = report.get("context_rows", selected)
                eligible = (report["missing"] > 0 and
                            any(row in activated and prompt == alt
                                for row, _, prompt, _ in rows))
            voice.record(stage="calibration", prompt=alt, poles=selected, support=report,
                         accepted=eligible, reason=None if eligible else "no_matching_contrast")
            if eligible:
                pairs.append((alt, feedback))
    if not pairs:
        raise ValueError("None of the contrast cues reached their owner")
    return dict(data, format="mesh-voice-3", contrast=memory.state_dict()), pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("lessons", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--bind-context", action="store_true")
    args = parser.parse_args()
    if args.destination.exists():
        parser.error("Choose a fresh output file")
    voice.verify_limiter()
    sys.path.insert(0, str(voice.ROOT))
    import torch
    torch.set_grad_enabled(False)
    data = torch.load(args.model, map_location="cpu", weights_only=True)
    if data["format"] not in {"mesh-voice-2", "mesh-voice-3"}:
        parser.error("Start from a v2 or v3 profile with uncalibrated CA3 rows")
    core = voice.build(data["cfg"])
    voice.restore(core, data, "native")
    base, pairs = calibrate(core, data, voice.read(args.lessons), bind_context=args.bind_context)
    result = voice.fit(core, data["cfg"], pairs, base, continuous=True)
    if not all(torch.equal(value, result["memory"][k]) for k, value in data["memory"].items()):
        raise RuntimeError("Training changed the underlying memory bank")
    voice.record(stage="calibrated", owners=list(result["contrast"]["rows"]),
                 pairs=len(pairs), memory=voice.fingerprint(*result["memory"].values()))
    with args.destination.open("xb") as file:
        torch.save(result, file)


if __name__ == "__main__":
    main()
