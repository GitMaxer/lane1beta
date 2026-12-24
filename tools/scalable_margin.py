"""Attribute the last live Coincidence-v1 score margin using only persisted data."""
import argparse
from collections import Counter
import os
from pathlib import Path
import sys


def describe(features, weights, ids):
    """Linear contributions to the actual winning margin, without changing W."""
    if features.shape != (516,) or weights.shape != (516, len(ids)) or len(ids) < 2:
        raise ValueError("Expected the 516-dimensional coincidence-v1 vocabulary")
    if not features.any():
        return dict(status="no_event")
    scores = features @ weights
    win = int(scores.argmax())
    runner_scores = scores.clone()
    runner_scores[win] = -float("inf")
    runner = int(runner_scores.argmax())
    contributions = {}
    for name, lo, hi in (("afferent",0,64), ("history",64,128), ("transition",128,384),
                         ("population",384,512), ("rate",512,516)):
        x = features[lo:hi]
        gap = weights[lo:hi, win] - weights[lo:hi, runner]
        contributions[name] = float(x @ gap)
    norms = weights.norm(dim=0)
    return dict(status="scored", winner=ids[win], runner=ids[runner], vocab=len(ids),
                margin=float(scores[win]-scores[runner]), parts=contributions,
                winner_weight_norm=float(norms[win]),
                winner_norm_rank=1+int((norms > norms[win]).sum()))


class Exposure:
    """Positive target credit is distinct from seeing a label or updating a negative."""
    def __init__(self, observed=(), credited=(), decisions=(), correct=()):
        self.observed, self.credited = Counter(observed), Counter(credited)
        self.decisions, self.correct = Counter(decisions), Counter(correct)

    def apply(self, receipt):
        tid = receipt["target_token_id"]
        if not receipt.get("deferred"):
            self.observed[tid] += 1
        if receipt["loss_status"] == "scored":
            prior = self.credited[tid]
            self.credited[tid] += 1
            if self.credited[tid] > self.observed[tid]:
                raise RuntimeError("Credited an unseen or already resolved position")
            prediction = receipt.get("predicted_before_update")
            if prediction is None:
                return "missing_prediction"
            self.decisions[tid] += 1
            if prediction == tid:
                self.correct[tid] += 1
                return "correct"
            return "wrong_after_credit" if prior else "first_credit_miss"
        return receipt["loss_status"]

    def export(self, positions, updates):
        if (self.observed.total() != positions or self.credited.total() != updates
                or not self.correct <= self.decisions <= self.credited <= self.observed or
                any(type(k) is not int or type(v) is not int or k < 0 or v <= 0
                    for counts in (self.observed,self.credited,self.decisions,self.correct) for k,v in counts.items())):
            raise RuntimeError("Decoder exposure does not balance against the live stream")
        return dict(observed=dict(self.observed), credited=dict(self.credited),
                    decisions=dict(self.decisions), correct=dict(self.correct))

    def summary(self):
        return dict(observations=self.observed.total(), updates=self.credited.total(),
                    measured_before_update=self.decisions.total(), correct_before_update=self.correct.total(),
                    seen=len(self.observed), taught=len(self.credited),
                    seen_without_credit=len(self.observed.keys()-self.credited.keys()))


def exposure_counts(io, state, source, *, reconstruct=False):
    """Reconstruct actual target frequencies from the committed train prefix."""
    from ziwago.app.tokenizer import _bpe_encode_piece, _GPT2_PAT, _init_bpe_worker, _worker_bpe_state

    p, plan, debt = state["progress"], state["plan"], state["deferred"]
    if debt["unlocated"] or io.digest(source) != plan["source"]:
        raise ValueError("Need the original source and all eventless addresses")
    if not reconstruct and state.get("exposure") is not None:
        counts = Exposure(**state["exposure"])
        counts.export(p["positions"], state["clock"]["updates"])
        return counts.observed, counts.credited
    root = io.voice.ROOT / "data/gpt2"
    _init_bpe_worker(str(root/"vocab.json"), str(root/"merges.txt"))
    vocab, merges, cache = _worker_bpe_state()
    chunk = plan["chunk"]
    missing = {(end, part*chunk+i) for _, end, part, bits, _, _ in debt["queue"]
               for i in range(bits.bit_length()) if bits & (1 << i)}
    seen, credited = Counter(), Counter()
    for row in io.records(source, split="train"):
        if row.cursor > p["cursor"] and not p["part"]:
            break
        ids = [t for part in _GPT2_PAT.findall(" "+row.answer.strip())
               for t in _bpe_encode_piece(part, vocab, merges, cache)]
        if row.cursor > p["cursor"]:
            ids = ids[:p["part"]*chunk]
        else:
            ids.append(vocab["<|endoftext|>"])
        for i, tid in enumerate(ids):
            seen[tid] += 1
            if (row.cursor, i) in missing:
                missing.remove((row.cursor, i))
            else:
                credited[tid] += 1
        if row.cursor > p["cursor"]:
            break
        if len(cache) > len(vocab):
            cache.clear()
    if missing or seen.total() != p["positions"] or credited.total() != state["clock"]["updates"]:
        raise ValueError("The live counts are insufficient to attribute training exposure")
    return seen, credited


def exposure(io, state, source, tokens):
    seen, credited = exposure_counts(io, state, source)
    return dict(observed=seen.total(), credited=credited.total(), distinct=len(credited),
                tokens=[dict(id=t, observed=seen[t], credited=credited[t],
                             frequency_rank=1+sum(v > credited[t] for v in credited.values()))
                        for t in tokens])


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import scalable_learning as io
    if os.name == "nt":
        io.verify_job()
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("snapshot", type=Path)
    args.add_argument("--source", type=Path)
    options = args.parse_args()
    path = options.snapshot
    state = io.load(path)
    loop = state["runtime"]["spiking_language_loop"]
    if state["format"] != "zsl-live-1" or loop["architecture_id"] != "mesh-coincidence-v1-64x2-history":
        raise ValueError("Expected a live coincidence-v1 snapshot")
    x = loop["last_features"]
    if "decoder_axis" in loop:
        u = loop["decoder_axis"]
        x = x - (x @ u) * u
    result = describe(x, loop["w_projector"], loop["token_ids"])
    if options.source and result["status"] == "scored":
        result["exposure"] = exposure(io, state, options.source, [result["winner"], result["runner"]])
    io.voice.record(stage="last_projection", snapshot=io.digest(path), tick=state["clock"]["tick"], **result)


if __name__ == "__main__":
    main()
