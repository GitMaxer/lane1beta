"""Wave63: qualify a same-history residual at the actual deterministic TTFS boundary."""
from copy import deepcopy
from .trainer_handoff import data_sha256


def preview(codec, vector):
    """Use the host codec, but isolate its mutable diagnostic reports."""
    import torch.nn.functional as F
    copy = deepcopy(codec)
    name = copy.ROLE_SLOT_NAMES[0]
    events, _ = copy.encode_roles_into_theta_spike_train({name: vector})
    decoded = copy.decode_roles_from_theta_spike_train(events)
    return events, F.normalize(decoded[name].to(vector), dim=0)


def compare(base, candidate, base_vector, candidate_vector):
    events, decoded = base
    other, output = candidate
    hamming = int(events.ne(other).sum())
    return {"analog_l2": float((candidate_vector-base_vector).norm()),
            "event_hamming": hamming, "changed_neurons": int(events.ne(other).any(dim=0).sum()),
            "decoded_l2": float((output-decoded).norm()),
            "event_sha256": data_sha256(other), "input_sha256": data_sha256(output),
            "distinct": bool(hamming and not output.equal(decoded))}


def qualify(codec, base, candidate, row, mode, rebuild):
    """No target/score access. Choose smallest dose on a fixed descending-power grid.

    The audit arm retains its original dose; qualified arm cannot exceed it.
    All candidates use the same history and the same base mesh state.
    """
    if mode not in ("audit", "qualified"):
        raise ValueError("Invalid codec residual policy")
    passive = preview(codec, base)
    baseline = compare(passive, passive, base, base)
    trials = []
    chosen, selected_row, selected = base, dict(row), baseline
    fraction = 0.
    if row["status"] == "applied":
        for f in ((1.,) if mode == "audit" else (.25, .5, 1.)):
            vector, receipt = (candidate, row) if f == 1. else rebuild(f)
            evidence = compare(passive, preview(codec, vector), base, vector)
            trials.append({"fraction": f, "alpha": receipt["alpha"], **evidence})
            if mode == "audit" or evidence["distinct"]:
                chosen, selected_row, selected = vector, dict(receipt), evidence
                fraction = f
                break
        if not fraction:
            selected_row.update(status="codec_abstain", alpha=0., norm_after=row["norm_before"])
    else:
        # Even a nominally inactive intervention must agree with the host input.
        chosen = candidate
        selected = compare(passive, preview(codec, candidate), base, candidate)
    selected_row["codec"] = {"mode": mode, "fraction": fraction,
        "baseline": baseline, "selected": selected, "trials": trials}
    return chosen, selected_row
