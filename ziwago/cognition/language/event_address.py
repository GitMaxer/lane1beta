"""An episode has one sensory onset, however many windows received credit."""
from __future__ import annotations

from collections import Counter

from .word_address import word_addresses


def _sites(text):
    # Keep word order, repeats and short names. Hex strings survive both
    # weights_only and JSON export without truncating the 65-bit addresses.
    return tuple(format(x, "x") for x in word_addresses(text.casefold()))


def address(row, offset):
    return dict(event_id=f"{row.key}/{row.cursor}", window_offset=offset,
                cue_sites=_sites(row.instruction or row.prompt) if offset == 0 else ())


def locate(address, pos, *, episode_end=False):
    if address is None:
        return {}
    offset = address["window_offset"]
    if type(offset) is not int or offset < 0 or pos < 0 or not address["event_id"]:
        raise ValueError("Invalid source position")
    result = dict(event_id=address["event_id"], window_offset=offset, event_position=offset+pos)
    if episode_end and offset == 0:
        result["cue_sites"] = address["cue_sites"]
    return result


def report_replay(stats, receipt, *, episode_ids=None, transfer=None):
    """Trace what was played. A queued token and a whole SWR window differ."""
    names = ("event_id", "window_offset", "event_position", "pair_id",
             "target_position", "target_token_id")
    entry = {key: receipt.get(key) for key in names} if isinstance(receipt, dict) else {}
    status = "legacy_or_missing"
    if entry.get("event_id") is not None:
        pos = entry["target_position"]
        valid = (bool(entry["pair_id"]) and all(type(entry[key]) is int and entry[key] >= 0
                 for key in names if key not in ("pair_id", "event_id"))
                 and entry["event_position"] == entry["window_offset"] + pos)
        if episode_ids is not None:
            valid = valid and pos == len(episode_ids)-1 and entry["target_token_id"] == episode_ids[pos]
        status = "present" if valid else "inconsistent"
    if transfer is not None:
        entry.update(transfer)
    if episode_ids is not None:
        entry["window_size"] = len(episode_ids)
    counts = stats.setdefault("locator_status_counts", {})
    counts[status] = counts.get(status, 0) + 1
    records = stats.setdefault("locators", [])
    if len(records) < 256:
        records.append(dict(entry, status=status))
    else:
        stats["locator_omitted"] = stats.get("locator_omitted", 0) + 1


def _ranks(sites):
    counts = Counter()
    ranks = {}
    for i, site in enumerate(sites):
        counts[site] += 1
        ranks[site, counts[site]] = i
    return ranks


def _overlap(probe, stored, freq):
    """Frequency-weighted Jaccard, discounted by order disagreement.

    Compare ranks within the shared subsequences so insertions are charged
    once (in union mass). Swapping the two participants changes the score.
    """
    common = probe.keys() & stored.keys()
    if not common:
        return 0.
    left = sorted(common, key=probe.get)
    right = {key: i for i, key in enumerate(sorted(common, key=stored.get))}
    span = max(1, len(left)-1)
    support = sum((1.-abs(i-right[key])/span)/freq[key[0]] for i,key in enumerate(left))
    union = sum(1./max(1, freq[k[0]]) for k in sorted(probe.keys() | stored.keys()))
    return support/union


def reinstate(episodes, prompt, default, transmitted, *, document_counts=None):
    """Compete only sensory addresses. Neither target IDs nor logits enter.

    A unique exact sensory match reinstates the original cortical query.
    Unexplained or tied evidence stays with the ordered current stimulus.
    Never treat another window of the same event as an independent vote.
    """
    import torch
    import torch.nn.functional as F
    entries = {}
    for ep in episodes:
        payload = ep[5] if len(ep) > 5 else None
        if not isinstance(payload, dict):
            continue
        receipt = payload.get("learning_receipt") or {}
        if receipt.get("window_offset") == 0 and receipt.get("cue_sites"):
            entries[receipt["event_id"]] = (receipt["cue_sites"], payload.get("query"))
    probe = _ranks(_sites(prompt))
    if not entries or not probe:
        return default, dict(onsets=len(entries), route="unindexed")
    freq = (Counter(site for sites, _ in entries.values() for site in set(sites))
            if document_counts is None else document_counts)
    ranked = sorted((min(1., _overlap(probe, _ranks(sites), freq)), event)
                    for event, (sites, _) in entries.items())
    first, event = ranked[-1]
    second = ranked[-2][0] if len(ranked) > 1 else 0.
    share = (first-second)/(1.-second) if first > second else 0.
    sensory = F.normalize(torch.as_tensor(transmitted, device=default.device, dtype=default.dtype), dim=0)
    # A non-winning/tied memory contributes exactly zero. Do not dereference
    # its payload: an unrelated legacy record must not block sensory input.
    if share:
        raw_memory = entries[event][1]
        if not isinstance(raw_memory, torch.Tensor):
            raise ValueError("Corrupt episode query")
        memory = raw_memory.detach().to(default)
        norm = memory.norm()
        if (memory.shape != default.shape or not torch.isfinite(memory).all()
                or not torch.isfinite(norm) or not norm):
            raise ValueError("Corrupt episode query")
        chosen = (1.-share)*sensory + share*F.normalize(memory, dim=0)
    else:
        chosen = sensory
    if not chosen.norm():
        raise ValueError("Opposed sensory and episodic inputs cancelled")
    return F.normalize(chosen, dim=0), dict(
        route="onset", onsets=len(entries), event_id=event if share else None,
        overlap=first, competitor=second, memory_share=share)
