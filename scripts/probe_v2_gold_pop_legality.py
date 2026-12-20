"""Print concrete examples where dependency-derived POP conflicts with runtime state.

Run under tools/limited_run.py. The probe uses the pinned train split and
replays the exact gold role/action sequence through State.advance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v2_spec import in_capped_job
from ziwago.v2_spec.config import Config
from ziwago.v2_spec.data import load_cached_corpus
from ziwago.v2_spec.learning import Automaton, gold_actions
from ziwago.v2_spec.state import BOUNDARY_WORDS, EOS_TOKEN, FixedVectors, State
from ziwago.v2_spec.config import HARD


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path,
                        default=Path("D:/Ziwago18-storage/v1_spec/annotated_ud2000.json"))
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args(argv)
    if not in_capped_job():
        parser.error("Run under tools/limited_run.py with RAM <=55% and CPU <=50%")
    corpus, _ = load_cached_corpus(args.cache)
    documents = corpus["train"]
    config = Config.load()
    vocabulary = __import__("ziwago.v2_spec.state", fromlist=["Vocabulary"]).Vocabulary(documents)
    vectors = FixedVectors(vocabulary, config)
    automaton = Automaton(vectors, config)
    rows = []
    total_gold_pop = ready = not_ready = 0
    replay_mismatches = {"role": 0, "depth": 0, "action": 0}
    for doc_id, document in enumerate(documents):
        labels = gold_actions(document, config.d_max)
        state = State(vectors, automaton, config)
        for position, token in enumerate((*document, EOS_TOKEN)):
            state.prepare_next()
            gold = labels[position]
            context = labels.contexts[position]
            pre = {"role": state.r, "depth": state.p, "predicate": state.predicate,
                   "predicate_seen": state.predicate_seen,
                   "filled": sorted(state.filled), "boundary_pending": state.boundary_pending}
            replay_mismatches["role"] += int(state.r != context["role"])
            replay_mismatches["depth"] += int(state.p != context["depth"])
            if gold == "POP":
                total_gold_pop += 1
                can_close = state.p > 0 and state.predicate_seen
                ready += int(can_close)
                not_ready += int(not can_close)
                if not can_close and len(rows) < args.limit:
                    rows.append({"doc_id": doc_id, "position": position,
                        "surface": token.text, "lemma": token.lemma, "upos": token.upos,
                        "deprel": token.deprel, "gold_context": context, "runtime_pre": pre,
                        "sentence": [{"text": item.text, "upos": item.upos,
                            "deprel": item.deprel, "head": item.head,
                            "role": item.role, "action": labels[index],
                            "gold_depth": labels.depths[index]}
                            for index, item in enumerate(document)
                            if max(0, position-12) <= index < min(len(document), position+8)]})
            if token.text == "EOS":
                break
            old_sample = automaton._rollout_sample
            automaton._rollout_sample = (token.role, gold)
            try:
                transition = state.advance(token, predicted_role=token.role,
                    predicted_concept=vocabulary.concept(token),
                    boundary=(token.text in HARD or token.text in BOUNDARY_WORDS),
                    forced_action=gold)
            finally:
                automaton._rollout_sample = old_sample
            replay_mismatches["action"] += int(transition["action"] != gold)
            state.last_word = token.text
    print(json.dumps({"version": config.version, "documents": len(documents),
        "gold_pop": total_gold_pop, "runtime_closure_ready": ready,
        "runtime_closure_not_ready": not_ready, "replay_mismatches": replay_mismatches,
        "examples": rows}, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
