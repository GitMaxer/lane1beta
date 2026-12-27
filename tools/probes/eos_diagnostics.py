"""Wave48 post-decoding evidence; never influences generation or training."""


def diagnose_eos(output, accepted_ids, eos, ticks):
    ids = output.get("selected_surface_token_ids")
    decisions = output.get("selected_decoder_decision_token_ids")
    finish = output.get("generation_finish_reason")
    valid_ids = (isinstance(ids, list) and isinstance(decisions, list)
                 and all(type(t) is int and t >= 0 for t in ids + decisions))
    entered = output.get("main_beam_entered") is True
    beam = output.get("generation_route") == "beam_decoder"
    target_lengths = sorted({len(r) for r in accepted_ids})
    committed = bool(valid_ids and decisions and decisions[-1] == eos
                     and output.get("eos_selected") is True and finish == "learned_eos")
    if ticks <= 0:
        reason = "no_physical_ticks"
    elif finish in ("no_mesh_event", "empty_distribution"):
        reason = finish
    elif not entered or not beam:
        reason = "no_native_beam"
    elif not valid_ids or not decisions:
        reason = "unavailable_invalid_receipt"
    elif committed:
        if tuple(ids) in accepted_ids:
            reason = "valid_eos_correct"
        elif not ids:
            reason = "premature_eos_empty"
        elif target_lengths and len(ids) < target_lengths[0]:
            reason = "early_eos_shorter_than_all_accepted"
        else:
            reason = "committed_eos_nonmatching"
    elif finish == "learned_eos":
        reason = "unverified_eos_commitment"
    else:
        reason = "non_eos_termination"
    return {"classification": reason, "committed_native_eos": committed and ticks > 0 and entered and beam,
            "physical_ticks": ticks, "main_beam_entered": entered,
            "generation_route": output.get("generation_route"), "finish_reason": finish,
            "surface_length": len(ids) if valid_ids else None,
            "decision_count": len(decisions) if valid_ids else None,
            "accepted_surface_lengths": target_lengths}
