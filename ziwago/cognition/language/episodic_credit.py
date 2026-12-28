"""Wave52: receipt-gated local contrast; no response or logit intervention."""
import math

MIN_QUERY_MATCH = .985
MAX_CONTRAST = .5
SUPPORTED = ("supported", "supported_previous_tick")


def verified_next(diagnostics):
    """Only unanimous exact-prefix, same-query, positive owner receipts.

    DualHippocampus has already checked DHT ownership, bound address and
    replay payload. Similarity is a consistency gate, not semantic proof.
    No teacher token is needed here, including when used for adaptive dwell.
    """
    if diagnostics.get("status") not in SUPPORTED:
        return None, []
    recalled = set(diagnostics.get("recalled_episode_ids", ()))
    eligible = []
    for row in diagnostics.get("episode_comparisons", ()):
        if (row.get("status") != "positive" or row.get("prefix_match") is not True
                or row.get("dht_episode_id") not in recalled):
            continue
        q, strength, nxt = (row.get(k) for k in ("query_match", "strength", "next_token_id"))
        if (type(q) not in (int, float) or not math.isfinite(q) or q < MIN_QUERY_MATCH
                or type(strength) not in (int, float) or not math.isfinite(strength) or strength <= 0
                or type(nxt) is not int or nxt < 0):
            continue
        eligible.append((nxt, row["dht_episode_id"]))
    if not eligible or len({n for n, _ in eligible}) != 1:
        return None, []
    return eligible[0][0], sorted({i for _, i in eligible})


def credit_control(target, eos, votes, diagnostics, *, enabled):
    """The teacher target is used ONLY inside active native training.

    Candidate score advantage gates a bounded redistribution (not addition)
    of CE negative mass. EOS lessons use the unchanged native gradient.
    """
    if type(enabled) is not bool:
        raise ValueError("Invalid Wave52 credit flag")
    nxt, owners = verified_next(diagnostics)
    row = {"enabled": enabled, "verified_episode_ids": owners,
           "retrieval_status": diagnostics.get("status", "missing"),
           "direct_episode_ids": list(diagnostics.get("recalled_episode_ids", ())),
           "positive_comparisons": [
               {k: c.get(k) for k in ("dht_episode_id", "prefix_match", "query_match",
                                     "ca3_match", "strength", "next_token_id")}
               for c in diagnostics.get("episode_comparisons", ()) if c.get("status") == "positive"],
           "verified_next_id": nxt, "target_score": None, "foil_score": None,
           "relative_advantage": None, "requested_fraction": 0.}
    if target == eos:
        return {**row, "status": "native_eos"}
    if nxt is None:
        return {**row, "status": "no_verified_next"}
    if target != nxt:
        return {**row, "status": "episode_disagrees"}
    if (target not in votes or len(votes) < 2 or any(
            type(k) is not int or type(v) not in (int, float) or
            not math.isfinite(v) or v <= 0 for k, v in votes.items())):
        return {**row, "status": "no_contrastive_scores"}
    score = float(votes[target])
    foil = max(float(v) for k, v in votes.items() if k != target)
    advantage = max(0., (score - foil) / score)
    row.update(target_score=score, foil_score=foil, relative_advantage=advantage)
    if advantage <= 0.:
        return {**row, "status": "ambiguous_scores"}
    return {**row, "status": "eligible",
            "requested_fraction": min(MAX_CONTRAST, advantage) if enabled else 0.}
