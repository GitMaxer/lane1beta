"""Bounded real Flat sensory/CA3 pilot with the canonical GPT-2 vocabulary.

Run against a pinned checkout and separately supplied public tokenizer assets.
This is a low-level diagnostic on a fresh small organism, NOT language training,
full-vocabulary generation, pretrained-checkpoint retention, or an equal-model
comparison. Custom segmentation emits only EXISTING GPT-2 IDs; a candidate with
no identical native token falls back to native byte IDs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from amnl_lexicon import Lexicon, rank_candidates
from amnl_intrinsic_pilot import train_bpe, encode_bpe
import amnl_unigram_reference as unigram
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER, _GPT2_BYTE_ENCODER
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import runtime_source_sha256


ASSET_SHA = {
    'vocab.json': '196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783',
    'merges.txt': '1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5',
}
TRAIN_TEXT = ('Alice met Bob.', 'Alice met Anna.', 'Bob met Alice.', 'Anna met Bob.')
TEST_TEXT = ('Alice', 'Alicia', 'Bob', 'Anna', 'not Alice', 'не Alice')
OLD_TEXT = ('Bob', 'Anna', 'Eve')
NEW_TEXT = 'Alice'


def canonical(text):
    return (' ' + text.strip()).encode('utf-8')


def model(assets, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    c = ZiwagoPureSynapticDialogueOrganismV14(
        root=assets, workers=1, cpu_threads=1, seed=seed,
        cortical_shape=(2, 128), speech_representation='coincidence')
    c.spiking_language_loop.learning_enabled = False
    return c


def inventory(c):
    raw_to_id = {}
    id_to_raw = {}
    for tid, token in c._id_to_token_raw.items():
        if tid == c.eos_token_id:
            continue
        try:
            raw = bytes(_GPT2_BYTE_DECODER[x] for x in token)
        except KeyError:
            continue
        if raw in raw_to_id:
            raise RuntimeError('ambiguous native byte inventory')
        raw_to_id[raw] = tid
        id_to_raw[tid] = raw
    byte_ids = [raw_to_id[bytes([b])] for b in range(256)]
    return raw_to_id, id_to_raw, byte_ids


def mapped(stream, lex, native, byte_ids):
    result = []
    for i in stream:
        raw = lex.units[i]
        if raw in native:
            result.append(native[raw])
        else:
            result.extend(byte_ids[b] for b in raw)
    return result


def lexicons():
    docs = [canonical(s) for s in TRAIN_TEXT]
    bpe, rules = train_bpe(docs)
    amnl = Lexicon()
    for raw, _ in rank_candidates(docs, min_count=2, max_bytes=8, max_candidates=2000):
        if len(amnl.units) >= 272:
            break
        parts = amnl.encode(raw)
        if len(parts) >= 2:
            amnl.add(parts)
    if len(bpe.units) != 272 or len(amnl.units) != 272:
        raise RuntimeError('could not train matched vocabulary sizes')
    unigram_lex, unigram_scores = unigram.train(docs, extra=16, iterations=10)
    return bpe, rules, amnl, unigram_lex, unigram_scores


def collision_summary(rows, key):
    # Compare one last-window output per distinct source string; a missing or
    # zero state is excluded, never reported as a successful separation.
    valid = [r for r in rows if r[key] is not None]
    pairs = [(a, b) for i, a in enumerate(valid) for b in valid[:i] if a['raw'] != b['raw']]
    return {'available_cases': len(valid), 'total_cases': len(rows),
            'eligible_pairs': len(pairs),
            'exact_equal_pairs': sum(a[key] == b[key] for a, b in pairs)}


def signature(t):
    if t is None or not isinstance(t, torch.Tensor) or not bool(torch.isfinite(t).all()) or not bool(t.any()):
        return None
    x = t.detach().cpu().contiguous().clone()
    x[x == 0] = 0
    return hashlib.sha256(x.numpy().tobytes()).hexdigest()


def present(c, ids, *, learning):
    start = int(c.chemistry.tick)
    loop = c.spiking_language_loop
    inputs = []
    last = None
    for i, tid in enumerate(ids):
        v = c.get_vec64(tid)
        inputs.append(v)
        last = c.life.present(c, v, plastic_override=learning,
                              hippocampal_learning_override=learning)
        last.language_onset = (i == 0)
        loop.predict(last, [])
    if last is None:
        raise ValueError('empty stimulus')
    hippo = c.life._last_hippo
    mesh = last.zone_event_frames[-1].mesh_activity if last.zone_event_frames else None
    return {'ticks': int(c.chemistry.tick) - start,
            'input': signature(torch.stack(inputs).mean(0)),
            'ca3': signature(hippo.hippo.ca3 if hippo is not None else None),
            'mesh': signature(mesh) if loop.last_spike_nonzero else None,
            'decoder': signature(loop.last_features) if loop.last_spike_nonzero else None,
            'eventful': bool(loop.last_spike_nonzero)}


def compare_tokenizers(assets, seed):
    c = model(assets, seed)
    try:
        native, id_raw, byte_ids = inventory(c)
        bpe, rules, amnl, uni_lex, uni_scores = lexicons()
        arms = {
            'gpt2_native': lambda text: c.encode_text(text),
            'bytes': lambda text: [byte_ids[b] for b in canonical(text)],
            'byte_bpe': lambda text: mapped(encode_bpe(canonical(text), rules), bpe, native, byte_ids),
            'reference_unigram': lambda text: mapped(unigram.encode(canonical(text), uni_lex, uni_scores), uni_lex, native, byte_ids),
            'frequency_amnl': lambda text: mapped(amnl.encode(canonical(text)), amnl, native, byte_ids),
        }
        result = {}
        for name, encode in arms.items():
            rows = []
            seen_native_ids = set()
            for text in TEST_TEXT:
                raw = canonical(text)
                ids = encode(text)
                seen_native_ids.update(ids)
                if b''.join(id_raw[i] for i in ids) != raw:
                    raise RuntimeError('native token bytes do not match canonical source')
                with c.evaluation_context():
                    rec = present(c, ids, learning=False)
                rows.append(dict(raw=raw.hex(), tokens=len(ids), **rec))
            result[name] = {'source_bytes': sum(len(canonical(t)) for t in TEST_TEXT),
                            'native_tokens': sum(r['tokens'] for r in rows),
                            'distinct_native_ids': len(seen_native_ids),
                            'ticks': sum(r['ticks'] for r in rows),
                            'eventful_cases': sum(r['eventful'] for r in rows),
                            'collisions': {k: collision_summary(rows, k) for k in ('input', 'ca3', 'mesh', 'decoder')},
                            'cases': rows}
        result['inventory'] = {'gpt2_native_size': len(c._id_to_token_raw),
            'bpe_lexicon_size': len(bpe.units), 'amnl_lexicon_size': len(amnl.units),
            'unigram_lexicon_size': len(uni_lex.units),
            'unigram_training': 'fixed train-only substring candidates; 10 EM iterations; not SentencePiece',
            'bpe_composites_in_native_vocab': sum(x in native for x in bpe.units[256:]),
            'amnl_composites_in_native_vocab': sum(x in native for x in amnl.units[256:]),
            'unigram_composites_in_native_vocab': sum(x in native for x in uni_lex.units[256:]),
            'fallback': 'native GPT-2 byte IDs', 'gpt2_eos': c.eos_token_id}
        return result
    finally:
        c.close()


def recall(hippo, cues):
    """Native CA3 completion of stored actual activations; no physical tick."""
    targets = [(cue >= cue.mean()).float() for cue in cues]
    matrix = []
    for cue in cues:
        output = hippo.ca3_retrieve(cue)
        row = []
        for target in targets:
            denom = output.norm() * target.norm()
            row.append(float((output * target).sum() / denom) if float(denom) else None)
        matrix.append(row)
    strict_correct = 0
    ties = 0
    for i, row in enumerate(matrix):
        if any(value is None for value in row):
            continue
        top = max(row)
        winners = [j for j, score in enumerate(row) if top - score <= 1e-6]
        strict_correct += int(winners == [i])
        ties += int(len(winners) > 1)
    return {'own_cosine': [row[i] for i, row in enumerate(matrix)],
            'similarity_matrix': matrix, 'strict_top1_correct': strict_correct,
            'tied_queries': ties, 'queries': len(cues)}


def ca3_conditions(hippo):
    return {'ach': float(getattr(hippo, '_ach', 1.0)),
            'adenosine': float(getattr(hippo, 'adenosine', 0.0)),
            'theta_osc': float(hippo.theta_osc())}


def retention_arm(assets, seed, *, expanded, repeats):
    c = model(assets, seed)
    try:
        native, _, byte_ids = inventory(c)
        lex = Lexicon()
        old_streams = [lex.encode(canonical(t)) for t in OLD_TEXT]
        hippo = c.life.hippo.episodic
        loop = c.spiking_language_loop
        old_ids = list(dict.fromkeys(tid for text in OLD_TEXT for tid in c.encode_text(text)))
        old_ids.append(c.eos_token_id)
        loop.learning_enabled = True
        loop.ensure_tokens(old_ids)
        loop.learning_enabled = False
        if loop.token_ids != old_ids:
            raise RuntimeError('unexpected old native decoder IDs')
        cues, old_features = [], []
        for text in OLD_TEXT:
            # Capture every cue under the SAME pre-training state. Previously
            # storing after each capture let earlier writes affect later cues.
            with c.evaluation_context():
                present(c, c.encode_text(text), learning=False)
                cue = c.life._last_hippo.hippo.ca3.detach().clone()
                feature = loop.decoder_input(loop.last_features).detach().clone() if loop.last_spike_nonzero else None
            if not hippo._has_informative_ca3_pattern(cue):
                raise RuntimeError('silent or constant old CA3 cue')
            cues.append(cue)
            old_features.append(feature)
        for cue in cues:
            hippo.ca3_store(cue)
        before_stored = hippo.n_stored
        initial = {'cue_digests': [signature(cue) for cue in cues],
                   'decoder_feature_digests': [signature(f) for f in old_features],
                   'decoder_ids': list(loop.token_ids),
                   'decoder_weights_digest': signature(loop.w_projector),
                   'w_ca3_digest': signature(hippo.w_ca3),
                   'w_ca3_seq_digest': signature(hippo.w_ca3_seq),
                   'w_ca3_assoc_digest': signature(hippo.w_ca3_assoc),
                   'conditions': ca3_conditions(hippo)}
        before = recall(hippo, cues)
        prior_units = tuple(lex.units)
        old_weights = loop.w_projector.detach().clone()
        old_mapping = tuple(loop.token_ids)
        if expanded:
            lex.add(list(canonical(NEW_TEXT)))
        if tuple(lex.units[:len(prior_units)]) != prior_units:
            raise RuntimeError('old lexical definitions changed')
        if any(lex.decode(ids) != canonical(t) for ids, t in zip(old_streams, OLD_TEXT)):
            raise RuntimeError('old lexical streams cannot decode')
        ids = mapped(lex.encode(canonical(NEW_TEXT)), lex, native, byte_ids)
        if expanded:
            if len(ids) != 1 or ids[0] in old_mapping:
                raise RuntimeError('composite must map to a new active native ID')
            loop.learning_enabled = True
            loop.ensure_tokens(ids)
            loop.learning_enabled = False
        if tuple(loop.token_ids[:len(old_mapping)]) != old_mapping:
            raise RuntimeError('native decoder remapped old IDs')
        retained = loop.w_projector[:, :len(old_mapping)]
        eventful_features = [f for f in old_features if f is not None]
        logit_delta = 0.0
        new_wins = 0
        for feature in eventful_features:
            old_logits = feature @ old_weights
            kept_logits = feature @ retained
            logit_delta = max(logit_delta, float((old_logits - kept_logits).abs().max()))
            if expanded:
                new_wins += int(int((feature @ loop.w_projector).argmax()) >= len(old_mapping))
        growth = {'native_decoder_columns_before': len(old_mapping),
                  'native_decoder_columns_after': len(loop.token_ids),
                  'old_decoder_columns_bit_identical': torch.equal(old_weights, retained),
                  'max_old_decoder_weight_delta': float((old_weights-retained).abs().max()),
                  'old_feature_count': len(eventful_features),
                  'max_old_logit_delta_fixed_features': logit_delta,
                  'old_features_new_column_wins': new_wins,
                  'ca3_weights_unchanged_by_growth': signature(hippo.w_ca3) == initial['w_ca3_digest']}
        tick0 = int(c.chemistry.tick)
        for _ in range(repeats):
            present(c, ids, learning=True)
        tick1 = int(c.chemistry.tick)
        after_conditions = ca3_conditions(hippo)
        after = recall(hippo, cues)
        return {'expanded': expanded, 'presentations': repeats, 'source_bytes': repeats * len(canonical(NEW_TEXT)),
                'token_ids': ids, 'actual_training_ticks': tick1 - tick0,
                'old_cues': len(cues), 'old_ca3_stored': before_stored, 'final_ca3_stored': hippo.n_stored,
                'distinct_old_ca3_cues': len(set(initial['cue_digests'])),
                'decoder_growth': growth,
                'initial': initial, 'final_conditions': after_conditions,
                'final_w_ca3_digest': signature(hippo.w_ca3),
                'old_streams_decodable': len(old_streams), 'before_recall': before, 'after_recall': after,
                'note': 'CA3 completion on stored physical cues; growth adds an existing GPT-2 ID to the active SLL, not a new token to GPT-2; no QA or full-organism retained-knowledge claim'}
    finally:
        c.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=71)
    args = p.parse_args()
    for name, expected in ASSET_SHA.items():
        actual = hashlib.sha256((args.assets / 'data/gpt2' / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'{name} digest mismatch')
    torch.set_num_threads(1)
    started = time.monotonic()
    pairs = {
        'equal_bytes_no_expansion': retention_arm(args.assets, args.seed, expanded=False, repeats=1),
        'equal_bytes_expansion': retention_arm(args.assets, args.seed, expanded=True, repeats=1),
        'equal_tick_budget_expansion': retention_arm(args.assets, args.seed, expanded=True, repeats=6),
    }
    states = [r['initial'] for r in pairs.values()]
    if not all(state == states[0] for state in states[1:]):
        raise RuntimeError('paired CA3 baselines do not match')
    if pairs['equal_bytes_no_expansion']['source_bytes'] != pairs['equal_bytes_expansion']['source_bytes']:
        raise RuntimeError('source-byte control mismatch')
    if pairs['equal_bytes_no_expansion']['actual_training_ticks'] != pairs['equal_tick_budget_expansion']['actual_training_ticks']:
        raise RuntimeError('physical-tick budget control mismatch')
    result = {'schema': 'amnl.native.pilot.v1', 'status': 'exploratory_NOT_ACCEPTED',
        'seed': args.seed, 'shape': [2, 128], 'threads': 1, 'torch': torch.__version__,
        'asset_sha256': ASSET_SHA, 'fresh_organism': True, 'pretrained_checkpoint': False,
        'runtime_source_sha256': runtime_source_sha256(),
        'probe_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'same_input_bytes_tokenizer_comparison': compare_tokenizers(args.assets, args.seed),
        'ca3_retention': pairs, 'seconds': round(time.monotonic() - started, 3),
        'limitations': ['single seed', 'small synthetic cases', 'fresh Flat, not trained checkpoint',
          'candidate units limited to existing GPT-2 IDs', 'external CA3 recall without physical ticks',
          'SLL growth registers an existing GPT-2 ID; no GPT-2 vocabulary mutation',
          'not learned language recall or free generation', 'input mean versus final CA3/Mesh/SLL window',
          'in-sample autoassociation; state and chemistry evolve during training',
          'non-byte GPT-2 front-end canonicalizes whitespace', 'reference Unigram is not SentencePiece']}
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'status': result['status'], 'output': str(args.output), 'seconds': result['seconds']}))


if __name__ == '__main__':
    main()
