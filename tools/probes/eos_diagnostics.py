"""Wave48 offline terminal diagnosis; never influences generation or training.

Checks returned receipt consistency, NOT independent native clock or event
provenance. For a physical claim use the existing bound generation probe.
"""


def _token(value):
    return type(value) is int and value >= 0


def _same_ids(value, expected):
    return isinstance(value, list) and all(_token(t) for t in value) and value == expected


def diagnose_eos(output, accepted_ids, eos, ticks):
    """Distinguish terminal states without conflating surface and decisions.

    Single-segment returned plain beam receipts only (no pointer expansion).
    Accepted token sequences must
    be explicit, nonempty and exclude EOS. No text decoding or trace repair.
    """
    if not isinstance(output, dict) or not _token(eos) or not _token(ticks):
        raise ValueError("invalid output, EOS token or physical tick count")
    if not isinstance(accepted_ids, (list, tuple, set, frozenset)) or not accepted_ids:
        raise ValueError("explicit accepted content sequences required")
    if any(not isinstance(row, (tuple, list)) or not row
           or any(not _token(t) or t == eos for t in row) for row in accepted_ids):
        raise ValueError("invalid accepted content sequence")
    accepted = {tuple(row) for row in accepted_ids}
    target_lengths = sorted({len(row) for row in accepted})
    ids = output.get("selected_surface_token_ids")
    decisions = output.get("selected_decoder_decision_token_ids")
    finish = output.get("generation_finish_reason")
    entered = output.get("main_beam_entered") is True
    beam = output.get("generation_route") == "beam_decoder"
    valid_ids = (isinstance(ids, list) and isinstance(decisions, list)
                 and all(_token(t) for t in ids + decisions))
    valid_surface = (valid_ids and eos not in ids and eos not in decisions[:-1]
                     and ids == [t for t in decisions if t != eos]
                     and type(output.get("generated_tokens_count")) is int
                     and output["generated_tokens_count"] == len(ids))
    flag = output.get("eos_selected")
    terminal_eos = bool(valid_ids and decisions and decisions[-1] == eos)
    good_terminal = (type(flag) is bool and flag is terminal_eos
                     and output.get("stopped_by_learned_eos") is terminal_eos
                     and (finish == "learned_eos") is terminal_eos
                     and output.get("segment_finish_reasons") == [finish])
    trace = output.get("token_evidence_trace")
    trace_valid = isinstance(trace, list) and bool(trace)
    selected = []
    terminal_uncommitted = False
    eventless_seen = False
    if trace_valid:
        for i, row in enumerate(trace):
            if (not isinstance(row, dict) or type(row.get("mesh_event_available")) is not bool
                    or not isinstance(row.get("decision"), dict)
                    or eventless_seen or (selected and selected[-1] == eos)):
                trace_valid = False
                break
            decision = row["decision"]
            eventful = row["mesh_event_available"]
            if decision.get("committed") is True:
                token = decision.get("selected_token_id")
                expected_surface = [] if token == eos else [token]
                if (not eventful or not _token(token)
                        or decision.get("status") != "selected_by_search"
                        or not _same_ids(decision.get("branch_token_ids"), selected + [token])
                        or not _same_ids(decision.get("surface_token_ids"), expected_surface)):
                    trace_valid = False
                    break
                selected.append(token)
            elif decision.get("committed") is False and decision.get("selected_token_id") is None:
                # The single-segment terminal record cannot have a later row.
                terminal_uncommitted = True
                eventless_seen = not eventful
                if (i != len(trace) - 1 or decision.get("status") != finish
                        or not _same_ids(decision.get("branch_token_ids"), selected)
                        or not _same_ids(decision.get("surface_token_ids"), [])
                        or finish not in ("no_mesh_event", "empty_distribution",
                                          "invalid_logits_shape", "non_finite_logits")):
                    trace_valid = False
                    break
            else:
                trace_valid = False
                break
    trace_valid = (trace_valid and selected == decisions
                   and (terminal_uncommitted == (finish in (
                       "no_mesh_event", "empty_distribution", "invalid_logits_shape", "non_finite_logits")))
                   and (finish != "no_mesh_event" or eventless_seen))
    committed = bool(ticks > 0 and entered and beam and valid_surface
                     and good_terminal and trace_valid and terminal_eos)
    if ticks == 0:
        reason = "no_physical_ticks"
    elif not entered or not beam:
        reason = "no_native_beam"
    elif not valid_surface or not isinstance(finish, str) or not trace_valid:
        reason = "unavailable_invalid_receipt"
    elif not good_terminal:
        reason = "unverified_eos_commitment"
    elif finish in ("no_mesh_event", "empty_distribution"):
        reason = finish
    elif committed:
        if not ids:
            reason = "premature_eos_empty"
        elif tuple(ids) in accepted:
            reason = "valid_eos_correct"
        elif len(ids) < target_lengths[0]:
            reason = "early_eos_shorter_than_all_accepted"
        else:
            reason = "committed_eos_nonmatching"
    elif finish in ("invalid_logits_shape", "non_finite_logits"):
        reason = finish
    elif not decisions:
        reason = "unavailable_invalid_receipt"
    else:
        reason = "non_eos_termination"
    return {"classification": reason, "committed_native_eos": committed,
            "independently_observed": False,
            "physical_ticks": ticks, "main_beam_entered": entered,
            "generation_route": output.get("generation_route"), "finish_reason": finish,
            "surface_length": len(ids) if valid_ids else None,
            "decision_count": len(decisions) if valid_ids else None,
            "accepted_surface_lengths": target_lengths}
