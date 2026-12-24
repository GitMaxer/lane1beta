"""Re-present only previously eventless BPE positions in a later awake state.

An entry is (prior train cursor, end byte, chunk index, position bits, eligible
sleep cycle, historical). No copied activations, answers or artificial events.
"""
from collections import deque
import hashlib
import json
import time


# The historical trainer did not persist offsets. Admit only the complete
# artifact verified against the parent trajectory, never a hand-edited list.
RECONSTRUCTED = {
    "0517d2ea9a1e13e070a58747d7b337981bfb9c911de955b577668f7e859bba98":
        "c579b7d1cd1befa16e0ead13cb9c7c19a82ba70f69fa83f8b6ffafbcc0879232"
}


class Deferred:
    def __init__(self, progress, saved):
        if saved is None:
            saved = dict(queue=[], pending=0, recovered=0, historical_recovered=0,
                         unlocated=progress["silent"], attempts=0, cycle=-1, used=0)
        self.stats = saved.copy()
        self.q = deque(self.stats.pop("queue"))
        keys = set()
        for start, end, part, bits, due, old in self.q:
            if (not 0 <= start < end or min(part, due) < 0 or bits <= 0
                    or (end, part) in keys or type(old) is not bool):
                raise ValueError("Invalid or duplicate deferred window")
            keys.add((end, part))
        if (sum(entry[3].bit_count() for entry in self.q) != saved["pending"]
                or saved["pending"] + saved["recovered"] + saved["unlocated"] != progress["silent"]):
            raise ValueError("Inconsistent eventless position accounting")

    def export(self):
        return dict(self.stats, queue=list(self.q))

    def add(self, start, window, chunk, bits, due, historical=False):
        if bits:
            self.q.append((start, window.row.cursor, window.offset//chunk, bits, due, historical))
            self.stats["pending"] += bits.bit_count()

    def restore_addresses(self, stream, path, windows, basis):
        """One-time import against the pinned parent and its observed train prefix."""
        p, io, plan = stream.p, stream.io, stream.plan
        raw = path.read_bytes()
        data = json.loads(raw)
        digest = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
        n = self.stats["unlocated"]
        if (not n or self.q or data["snapshot"] != io.digest(stream.path)
                or RECONSTRUCTED.get(data["snapshot"]) != digest
                or data["source"] != plan["source"] or data["clock"] != stream.clock()
                or data["basis"] != basis or data["weights"] != stream.previous):
            raise ValueError("Reconstruction does not belong to this unmodified parent")
        requested = set()
        for end, pos, reason in data["unscored_end_byte_position_reason"]:
            if reason != "eventless" or type(end) is not int or type(pos) is not int:
                raise ValueError("Invalid address")
            requested.add((end, pos))
        if len(requested) != n or len(data["unscored_end_byte_position_reason"]) != n:
            raise ValueError("Incomplete or duplicate reconstruction")
        start = 0
        for w in windows(io, stream.core, stream.a.source, plan["chunk"], 0, 0):
            bits = 0
            for i in range(w.positions):
                key = (w.row.cursor, w.offset+i)
                if key in requested:
                    requested.remove(key)
                    bits |= 1 << i
            self.add(start, w, plan["chunk"], bits, p["cycles"], True)
            start = w.next_cursor[0]
            if w.next_cursor == (p["cursor"], p["part"]):
                break
        else:
            raise ValueError("Unreachable parent cursor")
        if requested:
            raise ValueError("Unobserved or held-out addresses in reconstruction")
        self.stats.update(unlocated=0, origin=data["snapshot"], manifest=hashlib.sha256(raw).hexdigest())
        stream.log(stage="addresses_imported", windows=len(self.q), **self.stats)

    def service(self, stream, windows, reserve):
        p, a, plan, stats = stream.p, stream.a, stream.plan, self.stats
        if a.reply_only or not a.revisit_windows or not self.q:
            return
        if stats["cycle"] != p["cycles"]:
            stats.update(cycle=p["cycles"], used=0)
        c = stream.core
        while (self.q and stats["used"] < a.revisit_windows and self.q[0][4] <= p["cycles"]
               and stream.ready() and not stream.expired()):
            start, end, part, bits, _, old = self.q[0]
            if a.replay_policy == "preserve" and bits.bit_count()+reserve > stream.replay_room:
                stream.log(stage="revisit_deferred", reason="replay_capacity", reserve=reserve,
                           room=stream.replay_room, requested=bits.bit_count())
                break
            it = windows(stream.io, c, a.source, plan["chunk"], start, part)
            try:
                w = next(it)
            finally:
                it.close()
            if w.row.cursor != end or w.offset != part*plan["chunk"]:
                raise ValueError("Deferred window does not resolve in this training stream")
            before = stream.clock()
            t = time.perf_counter()
            remaining, result = revisit(stream, w, bits)
            after = stream.clock()
            count = bits.bit_count()-remaining.bit_count()
            if after["updates"]-before["updates"] != count or count != len(result["resolved"]):
                raise RuntimeError("Unexpected credit on a context or already resolved token")
            self.q.popleft()
            stats["used"] += 1
            stats["attempts"] += result["attempted"]
            stats["pending"] -= count
            stats["recovered"] += count
            stats["historical_recovered"] += int(old)*count
            if remaining:
                self.q.append((start, end, part, remaining, p["cycles"]+1, old))
            stream.log(stage="revisit", end=end, offset=w.offset, historical=old,
                       cycle=p["cycles"], ticks=after["tick"]-before["tick"],
                       seconds=time.perf_counter()-t, clock=after, debt=stats,
                       remaining=[w.offset+i for i in range(remaining.bit_length()) if remaining>>i&1],
                       **result)


def revisit(stream, w, bits):
    """New perception in current physiology. Only a fresh target may receive SLL credit."""
    c, cfg, pair = stream.core, stream.plan["cfg"], w.pair
    loop, life = c.spiking_language_loop, c.life
    targets = pair.response_ids + ([c.eos_token_id] if pair.is_final else [])
    if not 0 < bits < (1 << len(targets)) or life.training_active:
        raise RuntimeError("Expected a valid deferred window outside a joint wave")
    q, poles, _ = c._prepare_language_query(
        c.decode_tokens(pair.stimulus_ids).strip(), c.compute_stimulus_vec64(pair.stimulus_ids),
        use_ngrams=c.use_ngrams, fast=True, hippocampal_learning_override=False,
        query_preparation_mode=cfg["query_preparation_mode"])
    q = c._decoder_query(q, poles)
    pair_id = c._training_pair_id(pair)
    stats = dict(context=0, attempted=0, resolved=[], blocked=False, eventless=0, credit_ticks=0,
                 applied_W=0., applied_E=0., applied_T=0., mesh_update=0.)
    for i in range(bits.bit_length()):
        if not stream.ready():
            stats["blocked"] = True
            break
        prefix = targets[:i]
        # A plastic target window captures tick-aligned Mesh eligibility.
        # Context uses the generation route, without a second local credit.
        wanted = bool(bits & (1 << i))
        _, out, _, ids = c._language_token_components(
            q, prefix, i, cortical_learning=wanted, hippocampal_learning=False,
            include_auxiliary_heads=wanted,
            episodic_votes=c._episodic_language_votes(q, prefix)[0],
            mesh_recovery_extra_windows=cfg["recovery"])
        if not wanted:
            stats["context"] += 1
            continue
        if not stream.ready():
            stats["blocked"] = True
            break
        stats["attempted"] += 1
        if loop.last_mesh_winner_count == 0:
            stats["eventless"] += 1
            continue
        gain = c._language_learning_gain()
        update = loop.learn(out, targets[i], ids, task_modulation=gain, modulators=c.modulator_bundle())
        if not update["updated"] or update["loss"] is None:
            raise RuntimeError(f"Unapplied fresh event: {update.get('skip_reason')}")
        cue, receipt = c._language_credit_receipt(
            pair_id, prefix, targets[i], q, out, update, address=pair.event_address)
        receipt["deferred"] = True
        if stream.exposure:
            stats.setdefault("decisions", []).append(
                (w.offset+i, targets[i], receipt["predicted_before_update"], stream.exposure.apply(receipt)))
        life.record_credit(c, cue, out, receipt["loss"],
                           learning_receipt=receipt, store_hippocampus=False)
        stats["resolved"].append(w.offset+i)
        stats["credit_ticks"] += update["mesh_credit_event_ticks"]
        for dst, src in (("applied_W","readout_applied_delta_norm"),
                         ("applied_E","mesh_vector_encoder_applied_delta_norm"),
                         ("applied_T","temporal_encoder_applied_delta_norm"),
                         ("mesh_update","mesh_update_norm")):
            stats[dst] += float(update[src])
        bits &= ~(1 << i)
    return bits, stats
