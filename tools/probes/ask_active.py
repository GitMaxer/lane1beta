"""Try real clarification turns on a disposable reader. No simulator or QA targets."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes.audit_active import PINS
from tools.probes.audit_predictive import PUBLISHED, REPORT
from tools.probes.stream_order import Reader
from ziwago.app.tokenizer import _init_bpe_worker
from ziwago.cognition.language.clarification import POLICIES
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat


def interact(reader, text, policy, budget, seed, *, ask=input, show=print):
    """Reply with a bit or decline. The question and turn come from Flat."""
    replies = {"yes": True, "y": True, "да": True, "д": True,
               "no": False, "n": False, "нет": False, "н": False,
               "skip": None, "?": None, "пропуск": None}
    row = Flat.observe_active_stream(reader, text, final=True, budget=budget,
                                     policy=policy, seed=seed)
    while q := row["question"]:
        show(f'[{q["turn"]}/{budget}] {q["yes"]+q["no"]} hypotheses. {q["text"]}')
        while True:
            key = ask("yes / no / skip > ").strip().casefold()
            if key in replies:
                break
        row = Flat.answer_clarification(reader, q, replies[key])
    batch, = row["batches"]
    show(f'{batch["stop"]} | hypotheses left {batch["survivors"]} | writes {len(batch["writes"])}')
    for ids, count in zip(batch["keys"], batch["positive"]):
        label = "+" if count == batch["survivors"] else "-" if not count else "?"
        show(f"{label} {reader.decode_tokens(ids).strip()}")
    return batch


def verified(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Fingerprint mismatch for {path.name}")
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--seed", type=int, choices=sorted(PINS), default=71)
    parser.add_argument("--policy", choices=POLICIES, default="gain")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--input", type=Path, help="UTF-8 binary-property observations")
    args = parser.parse_args()
    seed = args.seed
    folder = REPORT / f"seed{seed}"
    cfg = json.loads(verified(folder/"trace.jsonl", PUBLISHED[seed]).splitlines()[0])
    if args.input:
        text = args.input.read_text(encoding="utf-8")
    else:
        raw = verified(folder/"learning.jsonl", PINS[seed])
        text = " ".join(next(t["units"] for t in map(json.loads, raw.splitlines())
                             if t["stage"] == "old/B"))
    torch.set_num_threads(1)
    paths = [args.assets/"data/gpt2"/name for name in ("vocab.json", "merges.txt")]
    for path in paths:
        verified(path, cfg["assets"][path.name])
    paths = [str(p) for p in paths]
    _init_bpe_worker(*paths)
    reader = Reader(CompositionalVSABPEEncoder(*paths, seed=seed), cfg)
    budget = args.budget
    if budget is None:
        budget = 15 if args.policy == "robust" else 11
    try:
        interact(reader, text, args.policy, budget, seed)
    except (EOFError, KeyboardInterrupt):
        print("\nSession cancelled. No state was saved.", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
