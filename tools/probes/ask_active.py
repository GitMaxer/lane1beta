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
from ziwago.cognition.language.trust import profiles
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat


def interact(reader, text, policy, budget, seed, *, sources=(), witness=None, ask=input, show=print):
    """Reply with a bit or decline. The question and turn come from Flat."""
    replies = {"yes": True, "y": True, "да": True, "д": True,
               "no": False, "n": False, "нет": False, "н": False,
               "skip": None, "?": None, "пропуск": None}
    if policy == "counterfactual":
        row = Flat.observe_counterfactual_stream(reader, text, final=True, budget=budget,
                                                sources=sources or (), seed=seed)
    elif policy == "dependence":
        row = Flat.observe_dependence_stream(reader, text, final=True, budget=budget, sources=sources,
                                             witness=witness, seed=seed)
    elif policy == "trust":
        row = Flat.observe_trust_stream(reader, text, final=True, budget=budget, sources=sources)
    else:
        row = Flat.observe_active_stream(reader, text, final=True, budget=budget,
                                         policy=policy, seed=seed)
    while q := row["question"]:
        label = q["source"] if "source" in q else f'{q["yes"]+q["no"]} hypotheses'
        if q.get("action") == "observe":
            label = "Independent observation · " + label
        if q.get("action") == "experiment":
            commands = " → ".join(reader.decode_tokens(ids).strip() for ids in q["operators"])
            prompt = f'Reset to {int(q["start"])} · apply {commands} · terminal bit?'
            options = {"0": False, "1": True, "?": None, "skip": None}
            menu = "0 / 1 / skip > "
        else:
            prompt, options, menu = q["text"], replies, "yes / no / skip > "
        show(f'[{q["turn"]}/{budget}] {label} · {prompt}')
        while True:
            key = ask(menu).strip().casefold()
            if key in options:
                break
        if policy == "counterfactual":
            row = Flat.answer_counterfactual(reader, q, q["source"], options[key])
        elif policy == "dependence":
            row = Flat.answer_dependence(reader, q, q["source"], replies[key])
        elif policy == "trust":
            row = Flat.answer_trust(reader, q, q["source"], replies[key])
        else:
            row = Flat.answer_clarification(reader, q, replies[key])
    batch, = row["batches"]
    remaining = batch.get("remaining", batch["survivors"])
    show(f'{batch["stop"]} | hypotheses left {remaining} | writes {len(batch["writes"])}')
    if policy == "counterfactual":
        if batch["deferred"]:
            show("Unresolved signs withheld.")
        else:
            for name, indices in batch["conflicts"].items():
                show(f'{name} · contradicted reports {len(indices)}')
    if policy == "dependence":
        show(f'Checks {batch["checks"]} | worlds after checks {batch["remaining_after_checks"]}')
        for edge in batch["pairs"]:
            if edge["linked"]:
                show(f'Shared errors · {edge["left"]} / {edge["right"]} · {len(edge["shared_errors"])}')
        if batch["deferred"]:
            show("Unresolved signs withheld.")
    if batch.get("posterior"):
        stats = batch["posterior"]
        show(f'P(top) {stats["probability"]:.4f} | stable {stats["stable"]}')
        for name, p in stats["reliability"].items():
            show(f'{name} · estimated accuracy {p:.3f}')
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
    parser.add_argument("--policy", choices=(*POLICIES, "trust", "dependence", "counterfactual"),
                        default="gain")
    parser.add_argument("--sources", nargs="+", help="Local respondent IDs")
    parser.add_argument("--witness", help="Separate verified observation channel in dependence mode")
    parser.add_argument("--profiles-in", type=Path, help="Reuse a previous calibration file")
    parser.add_argument("--profiles-out", type=Path, help="Create a new calibration file")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--input", type=Path, help="UTF-8 binary-property observations")
    args = parser.parse_args()
    if args.policy in ("trust", "dependence") and not args.sources:
        parser.error("trust and dependence require --sources")
    if args.sources and args.policy not in ("trust", "dependence", "counterfactual"):
        parser.error("--sources requires trust, dependence or counterfactual")
    if args.policy != "dependence" and args.witness:
        parser.error("--witness requires --policy dependence")
    if args.policy != "trust" and (args.profiles_in or args.profiles_out):
        parser.error("profiles require --policy trust")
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
    if args.profiles_in:
        state = json.loads(args.profiles_in.read_text(encoding="utf-8"))
        profiles(state)
        reader.source_trust = state
    budget = args.budget
    if budget is None:
        budget = {"trust": 42, "dependence": 42, "robust": 15,
                  "counterfactual": 39 if args.sources else 15}.get(args.policy, 11)
    try:
        interact(reader, text, args.policy, budget, seed, sources=args.sources, witness=args.witness)
        if args.profiles_out:
            state = getattr(reader, "source_trust", None) or {"version": 1, "rows": []}
            with args.profiles_out.open("x", encoding="utf-8") as file:
                json.dump(state, file, ensure_ascii=False, indent=2)
    except (EOFError, KeyboardInterrupt):
        print("\nSession cancelled. No state was saved.", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
