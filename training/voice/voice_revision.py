"""Train one correctable episode or revise it. Training receipts stay outside the voice."""
from __future__ import annotations

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))

import argparse
import hashlib
from pathlib import Path
import sys
import unicodedata

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice


def key_for(prompt):
    return hashlib.sha256(unicodedata.normalize("NFC", prompt).encode("utf-8")).hexdigest()


def receipt_hash(key, receipt):
    raw = (key, receipt["row"], tuple(receipt["targets"]),
           voice.fingerprint(receipt["features"]))
    return hashlib.sha256(repr(raw).encode("ascii")).hexdigest()


def check_receipt(base, key, receipt):
    active = base.get("episodes", {}).get(key)
    if active is None or active != receipt_hash(key, receipt):
        raise ValueError("Missing, stale or mismatched teaching receipt")


def revise(core, base, pair, old=None, *, append_control=False):
    import torch

    prompt, answer = pair
    key = key_for(prompt)
    if old is not None:
        check_receipt(base, key, old)
    elif key in base.get("episodes", {}) or append_control:
        raise ValueError("This operation needs the previous training receipt")
    elif not prompt.strip() or not answer.strip():
        raise ValueError("Expected one nonempty lesson")
    rows = []
    observed = []
    loop = core.spiking_language_loop
    n = len(base["memory"]["w_ca3_attractors"])
    expected = n if old is None else old["row"]

    def capture(text, pos, q, out, ids, scores, target):
        if pos == 0:
            rows.extend(core.last_selected_ca3_pole_indices)
            if rows != [expected] or (getattr(core, "last_cue_support", None) or {}).get("missing"):
                raise ValueError(f"Unresolved episode owner: expected {expected}, observed {rows}")
        if not ids or not loop.last_spike_nonzero:
            raise ValueError(f"Incomplete episode at token {pos}")
        observed.append((target, loop.last_features.detach().clone()))

    # One single-prompt episode in both arms. Only a new association imprints
    # a pole. Correction uses the same CA3 row and the same neural stimulus.
    result = voice.fit(core, base["cfg"], [pair], base, continuous=old is not None,
                       observer=capture, retract=None if append_control else old)
    if len(result["memory"]["w_ca3_attractors"]) != n + int(old is None):
        raise ValueError("A new cue must own a distinct row")
    if old is not None and not all(torch.equal(value, result["memory"][name])
                                   for name, value in base["memory"].items()):
        raise RuntimeError("Revision changed CA3")
    expected_count = (int(base["statistics"]["counts"].sum()) + len(observed)
                      - (len(old["targets"]) if old is not None and not append_control else 0))
    if int(result["statistics"]["counts"].sum()) != expected_count:
        raise RuntimeError("Missing supervised event")
    # Keep a low rank receipt for training only. Group by column, without
    # preserving the response order or feeding any receipt to inference.
    observed.sort(key=lambda pair: pair[0])
    receipt = dict(row=expected, targets=[t for t, _ in observed],
                   features=torch.stack([x for _, x in observed]))
    digest = receipt_hash(key, receipt)
    if append_control:
        result["episodes"].pop(key)
    else:
        result.setdefault("episodes", {})[key] = digest
    voice.record(stage="episode", operation=("append_control" if append_control else
                 "replace" if old else "add"), row=expected, cue=key, receipt=digest,
                 observations=len(observed), total=expected_count,
                 retracted=len(old["targets"]) if old and not append_control else 0,
                 bank=voice.fingerprint(*result["memory"].values()),
                 capture=voice.fingerprint(receipt["features"]))
    return result, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("lesson", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--replace", type=Path)
    parser.add_argument("--append-control", action="store_true")
    args = parser.parse_args()
    sidecar = args.destination.with_suffix(".receipt.pt")
    if args.destination.exists() or sidecar.exists():
        parser.error("Provide a new destination")
    pair, = voice.read(args.lesson)
    if len(pair) != 2 or not all(isinstance(s, str) and s.strip() for s in pair):
        parser.error("Supply exactly one training pair")
    voice.verify_limiter()
    sys.path.insert(0, str(voice.ROOT))
    import torch
    torch.set_grad_enabled(False)
    base = torch.load(args.model, map_location="cpu", weights_only=True)
    old = torch.load(args.replace, map_location="cpu", weights_only=True) if args.replace else None
    result, receipt = revise(voice.build(base["cfg"]), base, pair, old,
                             append_control=args.append_control)
    if not args.append_control:
        with sidecar.open("xb") as f:
            torch.save(receipt, f)
    with args.destination.open("xb") as f:
        torch.save(result, f)


if __name__ == "__main__":
    main()
