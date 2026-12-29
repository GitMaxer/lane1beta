"""Tiny tokenizer-only smoke test. It is not a native Flat benchmark."""
import json
import time

from amnl_lexicon import Lexicon, rank_candidates


TRAIN = [b"Alice met Bob. Alice met Bob.", b"Bob met Alice. Alice met Bob."]
HELDOUT = [b"Alice met Bob. Bob met Alice!", b"Alicia did not meet Bob. Bob met Alice."]


def main():
    lex = Lexicon()
    # Frequency-only ablation. No physical evidence is invented or promoted.
    for raw, _ in rank_candidates(TRAIN, min_count=2, max_bytes=8, max_candidates=24):
        parts = lex.encode(raw)
        if len(parts) >= 2:
            lex.add(parts)
    result = {"kind": "synthetic_tokenizer_smoke_not_native", "train_documents": len(TRAIN),
              "heldout_documents": len(HELDOUT), "vocabulary_size": len(lex.units), "arms": {}}
    for name, composite in (("bytes", False), ("frequency_only_sidecar", True)):
        start = time.perf_counter()
        streams = [lex.encode(doc, composites=composite) for doc in HELDOUT]
        elapsed = time.perf_counter() - start
        result["arms"][name] = {"source_bytes": sum(map(len, HELDOUT)),
            "tokens": sum(map(len, streams)), "roundtrip_documents": sum(lex.decode(ids) == doc for ids, doc in zip(streams, HELDOUT)),
            "seconds_one_run_not_benchmark": elapsed}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
