"""Deterministic tiny synthetic segmentation comparison; not a Flat benchmark.

Two train-only byte-substring tokenizers use the same nominal 256+16 inventory.
The greedy BPE is a small reference implementation, not GPT-2 BPE or Unigram.
"""
from collections import Counter
import json

from amnl_lexicon import Lexicon, rank_candidates


TRAIN = [
    b"Alice meets Bob. Alice meets Bob.\n",
    b"Bob meets Alice. Bob meets Alice.\n",
    b"Anna does not meet Alice. Anna does not meet Bob.\n",
    b"Alice has 10 books. Bob has 11 books.\n",
]
HELDOUT = [
    b"Alicia meets Bob.\n", b"Alice meets Bob.\n",
    b"Anna does not meet Bob.\n", b"Anna does meet Bob.\n",
    b"Alice has 10 books.\n", b"Alice has 01 books.\n",
    "Алиса встретила Боба.\n".encode(), "ёж e\u0301 é\n".encode(),
]
EXTRA = 16


def substitute(tokens, pair, replacement):
    out = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i+1]) == pair:
            out.append(replacement)
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out


def train_bpe(documents):
    lex = Lexicon()
    streams = [list(d) for d in documents]
    rules = []
    while len(lex.units) < 256 + EXTRA:
        counts = Counter(pair for stream in streams for pair in zip(stream, stream[1:]))
        candidates = sorted(counts, key=lambda p: (-counts[p], p))
        pair = next((p for p in candidates if counts[p] >= 2 and
                     lex.units[p[0]] + lex.units[p[1]] not in lex.index), None)
        if pair is None:
            break
        index = lex.add(pair)
        rules.append((pair, index))
        streams = [substitute(s, pair, index) for s in streams]
    return lex, rules


def encode_bpe(raw, rules):
    ids = list(raw)
    for pair, replacement in rules:
        ids = substitute(ids, pair, replacement)
    return ids


def train_amnl(documents):
    lex = Lexicon()
    for raw, _ in rank_candidates(documents, max_bytes=8, max_candidates=2000):
        if len(lex.units) >= 256 + EXTRA:
            break
        ids = lex.encode(raw)
        if len(ids) >= 2:
            lex.add(ids)
    return lex


def summarize(lex, encode):
    streams = [encode(raw) for raw in HELDOUT]
    distinct_pairs = [(i, j) for i in range(len(HELDOUT)) for j in range(i)
                      if HELDOUT[i] != HELDOUT[j]]
    return {"vocabulary_size": len(lex.units), "source_bytes": sum(map(len, HELDOUT)),
            "tokens": sum(map(len, streams)),
            "roundtrip": sum(lex.decode(s) == raw for s, raw in zip(streams, HELDOUT)),
            "documents": len(HELDOUT), "exact_stream_collisions": sum(streams[i] == streams[j] for i,j in distinct_pairs),
            "eligible_pairs": len(distinct_pairs)}


def main():
    bpe, rules = train_bpe(TRAIN)
    amnl = train_amnl(TRAIN)
    byte = Lexicon()
    assert len(bpe.units) == len(amnl.units) == 256 + EXTRA
    before = [amnl.encode(raw) for raw in HELDOUT]
    units = tuple(amnl.units)
    amnl.add(list(b"new-only-piece"))
    assert tuple(amnl.units[:len(units)]) == units
    assert all(amnl.decode(ids) == raw for ids, raw in zip(before, HELDOUT))
    # Rebuild the pre-expansion snapshot for the matched-vocabulary result.
    amnl = train_amnl(TRAIN)
    result = {"status": "synthetic_intrinsic_only", "train_documents": len(TRAIN),
              "heldout_documents": len(HELDOUT), "lexical_old_streams_decodable_after_expansion": len(before),
              "arms": {"bytes": summarize(byte, byte.encode),
                       "small_byte_bpe": summarize(bpe, lambda s: encode_bpe(s, rules)),
                       "frequency_only_amnl": summarize(amnl, amnl.encode)},
              "limitations": ["not GPT-2", "no Unigram", "no physics evidence", "no Flat calls", "no learned memory test", "not an equal-compute experiment"]}
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
