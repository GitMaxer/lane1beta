"""Measure graph input available in explicit training splits before BCM/grounding admission."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from run_ziwago_v19 import _graph_statements
from ziwago.cortex.genesis_engine import CorticalRelationalWorldGraph


def coverage(path):
    digest = hashlib.sha256()
    families = defaultdict(set)
    raw_sentences = raw_parseable = approved = accepted = rows = 0
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split", "train") != "train":
                raise ValueError(f"Non-training row in {path}")
            rows += 1
            edges = families[row["family_id"]]
            sentence_split = re.split(r"(?<=[.!?])\s+", row["response"].strip())
            if isinstance(row.get("document"), str):
                sentence_split.extend(re.split(r"(?<=[.!?])\s+", row["document"].strip()))
            raw_sentences += len(sentence_split)
            raw_parseable += sum(CorticalRelationalWorldGraph._parse_clause(s) is not None
                                 for s in sentence_split)
            approved += len(row.get("approved_graph_statements", []))
            for sentence in dict.fromkeys(_graph_statements(row)):
                clause = CorticalRelationalWorldGraph._parse_clause(sentence)
                if clause is not None:
                    accepted += 1
                    edges.add(json.dumps(clause, sort_keys=True))
    return {"path": str(path), "sha256": digest.hexdigest(), "rows": rows,
            "families": len(families), "source_sentences": raw_sentences,
            "parseable_unapproved_sentences": raw_parseable,
            "approved_annotations": approved, "approved_parsed": accepted,
            "distinct_family_edges": sum(map(len, families.values())),
            "families_with_two_distinct_edges": sum(len(e) >= 2 for e in families.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_jsonl", type=Path, nargs="+")
    for path in parser.parse_args().train_jsonl:
        print(json.dumps(coverage(path)), flush=True)
