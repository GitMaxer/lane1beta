"""Tiny byte-fallback unigram segmentation reference trained by EM.

This is not SentencePiece: a bounded fixed substring candidate set is selected
from training text first, then unigram weights are fitted with forward/backward.
It is a deliberately small deterministic comparison, not a production tokenizer.
"""
import math

from amnl_lexicon import Lexicon, rank_candidates


def logadd(values):
    values = tuple(values)
    if not values:
        return -math.inf
    top = max(values)
    if top == -math.inf:
        return top
    return top + math.log(sum(math.exp(x - top) for x in values))


def edges(raw, lex):
    # Each position always has its byte edge; no unknown characters.
    return [[(i, len(unit)) for i, unit in enumerate(lex.units)
             if raw.startswith(unit, position)] for position in range(len(raw))]


def train(documents, *, extra=16, iterations=10, smoothing=1e-4):
    if not documents or any(not isinstance(d, bytes) for d in documents):
        raise ValueError('training documents must be nonempty byte sequences')
    if type(extra) is not int or extra < 0 or type(iterations) is not int or iterations < 1 or smoothing <= 0 or not math.isfinite(smoothing):
        raise ValueError('invalid unigram settings')
    lex = Lexicon()
    if extra:
        for raw, _ in rank_candidates(documents, min_count=2, max_bytes=8, max_candidates=2000):
            if len(lex.units) >= 256 + extra:
                break
            lex.add(list(raw))
    if len(lex.units) != 256 + extra:
        raise ValueError('insufficient distinct candidates')
    docs = [(raw, edges(raw, lex)) for raw in documents]
    logp = [-math.log(len(lex.units))] * len(lex.units)
    for _ in range(iterations):
        counts = [smoothing] * len(lex.units)
        for raw, graph in docs:
            n = len(raw)
            alpha = [-math.inf] * (n + 1)
            alpha[0] = 0.0
            for start in range(n):
                for tid, width in graph[start]:
                    end = start + width
                    alpha[end] = logadd((alpha[end], alpha[start] + logp[tid]))
            beta = [-math.inf] * (n + 1)
            beta[n] = 0.0
            for start in range(n - 1, -1, -1):
                beta[start] = logadd(logp[tid] + beta[start + width] for tid, width in graph[start])
            normalizer = alpha[n]
            if not math.isfinite(normalizer):
                raise RuntimeError('unreachable byte sequence')
            for start in range(n):
                for tid, width in graph[start]:
                    counts[tid] += math.exp(alpha[start] + logp[tid] + beta[start + width] - normalizer)
        total = sum(counts)
        logp = [math.log(n / total) for n in counts]
    return lex, tuple(logp)


def encode(raw, lex, logp):
    if not isinstance(raw, bytes) or len(logp) != len(lex.units) or any(not math.isfinite(x) for x in logp):
        raise ValueError('invalid source or unigram model')
    n = len(raw)
    scores = [-math.inf] * (n + 1)
    paths = [None] * (n + 1)
    scores[0] = 0.0
    for start, options in enumerate(edges(raw, lex)):
        for tid, width in options:
            end = start + width
            candidate = scores[start] + logp[tid]
            if candidate > scores[end]:
                scores[end] = candidate
                paths[end] = (start, tid)
    out = []
    while n:
        if paths[n] is None:
            raise RuntimeError('unreachable byte sequence')
        n, tid = paths[n]
        out.append(tid)
    return out[::-1]
