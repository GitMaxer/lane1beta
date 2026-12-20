"""UD EWT 2.15: separate --annotate-only / --require-cache runs via limited_run."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from numbers import Real
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scripts import setup_data
from ziwago.v1_spec.state import (Token, Vocabulary, FixedVectors, ManualAutomaton,
                                TrainedAutomaton, State, NONE, OTHER,
                                CONTENT_UPOS, ROLES, LegacyPositionalKey)
from ziwago.v1_spec.memory import Memory, _SparseKeys, gold_fields, stanza_tokens, training_transitions
from ziwago.v1_spec.decoder import Decoder
from ziwago.v1_spec.metrics import (calibrate_collisions, collision_metrics,
                                  aggregate_seeds, retrieval_metrics)

CACHE = Path("D:/Ziwago18-storage/v1_spec")
SEEDS, NOISES, BASELINES = (42, 43, 44), (0.0, 0.1, 0.3), ("A", "B", "C", "pos_idx")
MODES, SPLITS = ("teacher_forcing", "autonomous"), ("train", "dev", "test")
COUNTERS = ("a_empty_fallback", "premature_eos", "missing_eos", "invalid_eos_attempt")
DIAGNOSTICS = ("transition_calls", "h_nonzero_steps", "a_depleted_steps",
               "key_ablation_h_changed", "key_ablation_a_changed", "significant_events",
               "noise_eligible", "noise_applied")
EOS = Token("EOS", "EOS", "X", "dep", 0, "EOS")
PAIRS_PER_CLASS = 200
TABLE_METRICS = ("Acc_w", "Acc_r", "Acc_c", "Acc_b", "Acc_joint", "missing_eos_rate",
                 "premature_eos", "invalid_eos_attempt", "a_empty_fallback_rate", "C_eq", "C_diff")


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      default=json_default, separators=(",", ":"))


def fingerprint(value):
    return hashlib.sha256(encoded(value).encode("utf-8")).hexdigest()


def directory(path):
    if not path.is_dir():
        if not path.parent.is_dir():
            raise FileNotFoundError(f"Verify/create the parent directory first: {path.parent}")
        path.mkdir()


def save(path, value):
    text = encoded(value)  # Reject nonfinite measurements before touching the file.
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text + "\n", encoding="utf-8")
    temporary.replace(path)


def source_sentences(path):
    """Keep original # text and cross-check block alignment with the UD reader."""
    validated = setup_data.read_conllu(path)
    blocks, rows, comments = [], [], []

    def finish():
        if not rows:
            comments.clear()
            return
        index = len(blocks)
        if index >= len(validated) or tuple(rows) != validated[index]:
            raise ValueError(f"CoNLL-U block alignment failed: {path}, sentence {index}")
        texts = [line[len("# text ="):].removeprefix(" ")
                 for line in comments if line.startswith("# text =")]
        if len(texts) > 1 or (texts and not texts[0]):
            raise ValueError(f"Invalid # text metadata: {path}, sentence {index}")
        text = texts[0] if texts else " ".join(row[1] for row in rows)
        ids = [line[len("# sent_id ="):].strip()
               for line in comments if line.startswith("# sent_id =")]
        blocks.append({"source_sentence_index0": index, "sent_id": ids[0] if ids else None,
                       "integer_tokens": len(rows), "raw_text": text,
                       "text_origin": "original_#_text" if texts else "reconstructed_integer_FORM_space_join",
                       "reconstruction_reason": None if texts else "CoNLL-U # text missing; joined integer-token FORM with spaces (MWT spacing not recovered)",
                       "raw_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                       "source_rows_sha256": fingerprint(rows)})
        rows.clear()
        comments.clear()

    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.rstrip("\r\n")
            if not line:
                finish()
            elif line.startswith("#"):
                comments.append(line)
            else:
                fields = tuple(line.split("\t"))
                if fields[0].isdigit():
                    rows.append(fields)
    finish()
    if len(blocks) != len(validated):
        raise ValueError(f"CoNLL-U sentence count alignment failed: {path}")
    return blocks


def annotated_subset(args, config):
    started, selected, sources = perf_counter(), {}, {}
    version = metadata.version("stanza")  # Package metadata only, no import.
    if version != "1.8.2" or config["ud_ewt_version"] != "2.15":
        raise RuntimeError(f"Expected Stanza 1.8.2 / UD 2.15, found {version} / {config['ud_ewt_version']}")
    for split in SPLITS:
        path = Path(config[f"ud_ewt_{split}"]).resolve()
        alternate = ROOT / "data/ud_ewt" / path.name
        if not path.is_file() and alternate.is_file():
            path = alternate
        sha = setup_data.digest(path)
        if sha != config["ud_ewt_sha256"][split]:
            raise ValueError(f"Pinned UD {split} hash mismatch: {path}: {sha}")
        sentences = source_sentences(path)
        eligible = [s for s in sentences
                    if (args.min_tokens is None or s["integer_tokens"] >= args.min_tokens)
                    and (args.max_tokens is None or s["integer_tokens"] <= args.max_tokens)]
        wanted = getattr(args, split + "_count")
        chosen = eligible[:wanted]
        if len(chosen) != wanted:
            raise ValueError(f"Only {len(chosen)} eligible {split} sentences, requested {wanted}")
        indices = [s["source_sentence_index0"] for s in chosen]
        if len(set(indices)) != wanted or indices != sorted(indices):
            raise ValueError(f"Nonunique or reordered source selection: {split}")
        if args.min_tokens is None and args.max_tokens is None and indices != list(range(wanted)):
            raise ValueError(f"Selection is not the first {wanted} original {split} sentences")
        selected[split] = chosen
        sources[split] = {"path": str(path), "sha256": sha,
                          "expected_sha256": config["ud_ewt_sha256"][split],
                          "sentence_count": len(sentences), "selected_source_indices_verified": True,
                          "selected_count": len(chosen), "selected_indices_sha256": fingerprint(indices),
                          "reconstructed_text_count": sum(s["text_origin"] != "original_#_text" for s in chosen)}
    meta = {"schema": 2, "ud_ewt_version": config["ud_ewt_version"], "stanza_version": version,
            "processors": setup_data.PROCESSORS, "sources": sources, "selected": selected,
            "selection": {"policy": "first source sentences in source order; optional explicit length filters; no deduplication or truncation",
                          "min_integer_tokens": args.min_tokens, "max_integer_tokens": args.max_tokens,
                          "length_filter_enabled": args.min_tokens is not None or args.max_tokens is not None,
                          "requested_counts": {s: getattr(args, s + "_count") for s in SPLITS},
                          "synthetic_corpus_text": False},
            "config_sha256": setup_data.digest(args.config), "synthetic_EOS_per_document": 1,
            "adapter_sha256": {name: setup_data.digest(ROOT / "ziwago/v1_spec" / name)
                               for name in ("state.py", "memory.py")}}
    path, cached, reason, adapter_drift = args.annotation_cache, None, "absent", None
    if path.is_file():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached["metadata"] == meta:
                reason = "hit"
            else:
                old = cached["metadata"]
                drift = {k for k in set(old) | set(meta) if old.get(k) != meta.get(k)}
                # A retrieval-logic edit (e.g. v1.0.1 IDF) changes the memory.py file
                # hash without touching the stanza_tokens/Token annotation adapter.
                # Accept ONLY that stale adapter hash, never a selection/source/config
                # change; cached documents are still validated against the current
                # selection below. Reported via cache_status/adapter_hash_drift, not silent.
                if (drift == {"adapter_sha256"} and isinstance(old.get("adapter_sha256"), dict)
                        and set(old["adapter_sha256"]) == set(meta["adapter_sha256"])):
                    adapter_drift = {"cached": old["adapter_sha256"], "current": meta["adapter_sha256"]}
                    reason = "hit_adapter_hash_drift"
                else:
                    reason = "metadata_mismatch"
        except (ValueError, KeyError, TypeError) as error:
            reason = f"invalid_cache: {error}"
    if reason not in ("hit", "hit_adapter_hash_drift"):
        if args.require_cache or not args.annotate_only:
            raise RuntimeError(f"Verified annotation cache required: {path} ({reason}). Run --annotate-only with the same selection/config in a separate limited_run process first; no Stanza fallback in the benchmark.")
        import stanza
        import torch
        torch.set_num_threads(4)
        manifest = setup_data.ensure_models(stanza, Path(config["stanza_model_dir"]))
        cached = {"metadata": meta, "documents": {s: [] for s in SPLITS},
                  "annotated_utc": datetime.now(timezone.utc).isoformat(),
                  "stanza_models": {str(p): {"md5": md5, "sha256": setup_data.digest(p)}
                                    for p, md5 in manifest.items()}}
        with setup_data.trusted_stanza_load(torch, manifest):
            pipeline = stanza.Pipeline("en", model_dir=config["stanza_model_dir"],
                                       processors=setup_data.PROCESSORS, package=None,
                                       download_method=None, use_gpu=False, verbose=False)
            for split in SPLITS:
                for selection in selected[split]:
                    parsed = pipeline(selection["raw_text"])
                    tokens = stanza_tokens(parsed)
                    if not tokens or len(tokens) != sum(len(s.words) for s in parsed.sentences):
                        raise ValueError("Annotation adapter dropped parsed words")
                    cached["documents"][split].append([asdict(t) for t in [*tokens, EOS]])
                print(encoded({"event": "annotated_split", "split": split,
                               "documents": len(cached["documents"][split])}), flush=True)
        del pipeline
    documents, summaries = {}, {}
    for split in SPLITS:
        rows = cached["documents"][split]
        if len(rows) != len(selected[split]):
            raise ValueError(f"Cached document count mismatch: {split}")
        documents[split], summaries[split] = [], []
        for selection, tokens in zip(selected[split], rows):
            if len(tokens) < 2 or tokens[-1] != asdict(EOS):
                raise ValueError("Cache must contain parsed words and exactly one terminal EOS")
            document = [Token(**t) for t in tokens[:-1]]
            if any(t.role == "EOS" for t in document):
                raise ValueError("Unexpected EOS among parsed words")
            documents[split].append(document)
            summaries[split].append({**selection, "parsed_length": len(document),
                                     "length_with_EOS": len(tokens), "tokens_sha256": fingerprint(tokens),
                                     "exceeds_decoder_L_max": len(tokens) > config["L_max"],
                                     "parsed_tokens_exceed_L_max": len(document) > config["L_max"]})
    if reason in ("hit", "hit_adapter_hash_drift") and cached.get("parsed") != summaries:
        raise ValueError("Cached token hashes/parsed lengths disagree; refusing corrupt cache")
    cached["parsed"] = summaries
    if reason not in ("hit", "hit_adapter_hash_drift"):
        save(path, cached)
    return documents, {"metadata": meta, "parsed": summaries, "cache_path": str(path),
                       "cache_sha256": setup_data.digest(path), "cache_status": reason,
                       "adapter_hash_drift": adapter_drift,
                       "stanza_models": cached.get("stanza_models", {}),
                       "annotated_utc": cached["annotated_utc"], "seconds": perf_counter() - started}


def dataset_statistics(documents, vocabulary, selections, l_max):
    stats = {}
    for split, docs in documents.items():
        tokens = [t for doc in docs for t in doc]
        lengths = [len(doc) for doc in docs]
        concepts = {vocabulary.concept(t) for t in tokens}
        stats[split] = {"documents": len(docs), "parsed_tokens": len(tokens),
                        "EOS": len(docs), "tokens_including_EOS": len(tokens) + len(docs),
                        "EOS_share_including_EOS": len(docs) / (len(tokens) + len(docs)),
                        "unique_surfaces": len({t.text for t in tokens}),
                        "unique_surfaces_including_EOS": len({t.text for t in tokens} | {"EOS"}),
                        "distinct_raw_lemma_UPOS": len({(t.lemma, t.upos) for t in tokens}),
                        "distinct_content_lemma_UPOS": len({(t.lemma, t.upos) for t in tokens if t.upos in CONTENT_UPOS}),
                        "distinct_encoded_concepts_including_NONE_OTHER": len(concepts),
                        "distinct_encoded_concepts_including_EOS_NONE": len(concepts | {NONE}),
                        "distinct_known_encoded_concepts": len(concepts - {NONE, OTHER}),
                        "min_parsed_length": min(lengths), "max_parsed_length": max(lengths),
                        "mean_parsed_length": float(np.mean(lengths)), "L_max": l_max,
                        "source_integer_tokens_over_L_max": sum(s["integer_tokens"] > l_max for s in selections[split]),
                        "parsed_tokens_over_L_max": sum(n > l_max for n in lengths),
                        "length_including_EOS_over_L_max": sum(n + 1 > l_max for n in lengths),
                        "truncated_documents": 0, **vocabulary.shares(docs)}
    return stats


def collision_pairs(documents, selections, vocabulary):
    """Natural prefixes; equivalence is a retrieval LABEL, not semantic truth.

    Lengths 1..len(document) include terminal prefixes with gold EOS next.
    Unordered surface-prefix hash pairs are unique across both classes, even
    if duplicated corpus content occurs under different source indices.
    Identical surface endpoints are excluded. Endpoint reuse is reported.
    """
    if len(documents) != len(selections):
        raise ValueError("Collision source/document count mismatch")
    source_ids = [s["source_sentence_index0"] for s in selections]
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("Collision documents must have unique source indices")
    candidates, by_label, by_length = [], defaultdict(list), defaultdict(list)
    for index, (document, selection) in enumerate(zip(documents, selections)):
        gold = gold_fields(document, vocabulary)
        for length in range(1, len(document) + 1):
            prefix = document[:length]
            side = {"document_index0": index, "source_sentence_index0": source_ids[index],
                    "source_raw_text_sha256": selection["raw_text_sha256"],
                    "source_rows_sha256": selection["source_rows_sha256"],
                    "prefix_length": length, "next_label": gold[length],
                    "next_label_sha256": fingerprint(gold[length]),
                    "prefix_sha256": fingerprint([asdict(t) for t in prefix]),
                    "surface_prefix_sha256": fingerprint([t.text for t in prefix])}
            candidates.append(side)
            by_label[tuple(side["next_label"])].append(side)
            by_length[length].append(side)

    pairs, seen = {"eq": [], "diff": []}, set()

    def partners(left, pool, equivalent):
        for right in pool:
            if left["source_sentence_index0"] == right["source_sentence_index0"]:
                continue
            hashes = sorted((left["surface_prefix_sha256"], right["surface_prefix_sha256"]))
            if hashes[0] == hashes[1] or (left["next_label"] == right["next_label"]) != equivalent:
                continue
            pair_hash = fingerprint(hashes)
            if pair_hash not in seen:
                yield {"pair_sha256": pair_hash, "class": "eq" if equivalent else "diff",
                       "same_prefix_length": left["prefix_length"] == right["prefix_length"],
                       "left": left, "right": right}

    def collect(label, pool_for):
        # Round-robin anchors instead of filling a class from one sentence.
        streams = [partners(left, pool_for(left), label == "eq") for left in candidates]
        while streams and len(pairs[label]) < PAIRS_PER_CLASS:
            remaining = []
            for stream in streams:
                pair = next(stream, None)
                if pair is not None:
                    seen.add(pair["pair_sha256"])
                    pairs[label].append(pair)
                    remaining.append(stream)
                    if len(pairs[label]) == PAIRS_PER_CLASS:
                        return
            streams = remaining

    collect("eq", lambda left: by_label[tuple(left["next_label"])])
    collect("diff", lambda left: by_length[left["prefix_length"]])
    if len(pairs["diff"]) < PAIRS_PER_CLASS:
        collect("diff", lambda left: candidates)
    for label in ("eq", "diff"):
        if len(pairs[label]) != PAIRS_PER_CLASS:
            raise ValueError(f"Need exactly {PAIRS_PER_CLASS} unique natural cross-source {label} pairs; found {len(pairs[label])} among {len(candidates)} prefixes. No insertion, substitution, synthetic pair, or duplicate fallback is allowed.")
    return pairs


def pair_statistics(pairs):
    result = {}
    for label, rows in pairs.items():
        endpoints = [(p[side]["document_index0"], p[side]["prefix_length"])
                     for p in rows for side in ("left", "right")]
        result[label] = {"pairs": len(rows), "unique_pairs": len({p["pair_sha256"] for p in rows}),
                         "unique_prefix_endpoints": len(set(endpoints)),
                         "reused_endpoint_occurrences": len(endpoints) - len(set(endpoints)),
                         "source_documents": len({index for index, _ in endpoints}),
                         "same_length_pairs": sum(p["same_prefix_length"] for p in rows),
                         "both_next_EOS": sum(p["left"]["next_label"][0] == p["right"]["next_label"][0] == "EOS" for p in rows)}
    return result


def collision_scores(documents, pairs, vectors, automaton, key, noise, seed, split_id):
    required = defaultdict(set)
    for label in ("eq", "diff"):
        for pair in pairs[label]:
            for side in ("left", "right"):
                endpoint = pair[side]
                required[endpoint["document_index0"]].add(endpoint["prefix_length"])
    replay_keys = {}
    for index, lengths in sorted(required.items()):
        document = documents[index]
        if min(lengths) < 1 or max(lengths) > len(document):
            raise ValueError("Collision manifest requested a non-source prefix")
        uniforms = np.random.default_rng([seed, split_id, index]).random(len(document))
        state = State(vectors, automaton)
        # One replay per source, one snapshot per requested prefix, no edits.
        for position in range(max(lengths)):
            token = document[position]
            concept = vectors.vocabulary.concept(token)
            if concept not in (NONE, OTHER) and uniforms[position] < noise:
                concept = OTHER
            state.advance(token, predicted_role=token.role, predicted_concept=concept, boundary=None)
            if position + 1 in lengths:
                value = np.asarray(key(state), dtype=np.float64).copy()
                if value.ndim != 1 or not np.isfinite(value).all():
                    raise ValueError("Nonfinite or non-vector collision key")
                replay_keys[index, position + 1] = value
    scores = {}
    for label in ("eq", "diff"):
        values = []
        for pair in pairs[label]:
            left, right = [replay_keys[pair[s]["document_index0"], pair[s]["prefix_length"]]
                           for s in ("left", "right")]
            denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
            values.append(float(np.clip(np.dot(left, right) / denominator, -1, 1)) if denominator else 0.0)
        scores[label] = np.asarray(values)
    return scores["eq"], scores["diff"]


def checkpoint_criterion(metrics, thresholds):
    """Validation-only criterion; separation uses the existing convention."""
    fields_ok = (metrics["Acc_w"] >= 0.35 and metrics["Acc_r"] >= 0.55
                 and metrics["Acc_c"] >= 0.30 and metrics["Acc_b"] >= 0.80)
    return bool(not thresholds["separation_failed"] and (fields_ok or metrics["Acc_joint"] >= 0.08))


def checked_counts(values, name):
    if not isinstance(values, dict):
        raise ValueError(f"{name} must be a dictionary of numeric counters")
    for key, value in values.items():
        if not isinstance(value, Real) or not np.isfinite(value) or value < 0:
            raise ValueError(f"Invalid numeric counter {name}.{key}: {value!r}")
    return values


def memory_preflight(decoder, documents, gold, seed, selections):
    rows, hits, other_none, neighbors = [], 0, 0, 0
    votes = Counter({b: 0 for b in ("EOS", "BOUNDARY", "NONE")})
    for index, document in enumerate(documents):
        document_seed = int(np.random.SeedSequence([seed, 1, index]).generate_state(1)[0])
        result = decoder.run(document, mode="teacher_forcing", p_noise=0, seed=document_seed,
                             oracle_boundary=True, diagnostic_topk=True)
        for row in result["trace"]:
            concepts = row["topk_concepts"]
            if len(concepts) != 32:
                raise ValueError("Memory preflight requires exactly 32 actual neighbors per query")
            expected = gold[index][row["position"]][2]
            hit = expected in concepts
            hits += int(hit)
            other_none += sum(c in (OTHER, NONE) for c in concepts)
            neighbors += len(concepts)
            if row["valid_eos"]:
                votes[row["b_vote"]] += 1
            rows.append({"source_sentence_index0": selections[index]["source_sentence_index0"],
                         "position": row["position"], "gold": gold[index][row["position"]], "gold_concept": expected,
                         "gold_in_topk": hit, "topk_concepts": concepts,
                         "valid_eos": row["valid_eos"], "b_vote": row["b_vote"]})
            if len(rows) == 100:
                valid_queries = sum(votes.values())
                return {"queries": 100, "neighbors": neighbors, "gold_in_topk": hits / 100,
                        "gold_in_topk_hits": hits, "other_none_neighbors": other_none,
                        "other_none_frac": other_none / neighbors, "gamma": decoder.gamma,
                        "b_votes_when_valid_eos": dict(votes), "valid_eos_queries": valid_queries,
                        "b_vote_shares_when_valid_eos": {b: n / valid_queries if valid_queries else 0.0 for b, n in votes.items()},
                        "zero_denominator": valid_queries == 0,
                        "gamma20_trigger": hits / 100 > 0.7 and other_none / neighbors > 0.5,
                        "mode": "teacher_forcing", "p_noise": 0, "split": "dev", "raw_queries": rows}
    raise ValueError("Memory preflight requires at least 100 actual validation queries")


def top3_examples(decoder, documents, gold, selections, seed, n_docs=5, n_steps=10):
    examples = []
    for index, document in enumerate(documents[:n_docs]):
        document_seed = int(np.random.SeedSequence([seed, 1, index]).generate_state(1)[0])
        result = decoder.run(document, mode="teacher_forcing", p_noise=0, seed=document_seed,
                             oracle_boundary=True, top3_log=True)
        steps = [{"position": row["position"], "state": row["state"], "predicate": row["predicate"],
                  "gold_word": gold[index][row["position"]][0],
                  "top3_w": row.get("top3_w"), "top3_b": row.get("top3_b")}
                 for row in result["trace"] if row["position"] < n_steps]
        examples.append({"source_sentence_index0": selections[index]["source_sentence_index0"],
                         "steps": steps})
    return examples


def evaluate(decoder, documents, gold, mode, noise, seed, selections, split_id=2):
    started, predictions, raw = perf_counter(), [], []
    cache_hits, cache_misses = decoder.memory.neighbor_cache_hits, decoder.memory.neighbor_cache_misses
    counts, diagnostics, histograms = Counter({k: 0 for k in COUNTERS}), Counter(), defaultdict(Counter)
    words, roles, steps = Counter(), Counter(), 0
    if not documents or len(documents) != len(gold) or len(documents) != len(selections):
        raise ValueError("Evaluation must include every selected document and full gold labels")
    for index, document in enumerate(documents):
        if len(gold[index]) != len(document) + 1:
            raise ValueError("Gold labels must retain all positions and EOS")
        document_seed = int(np.random.SeedSequence([seed, split_id, index]).generate_state(1)[0])
        result = decoder.run(document, mode=mode, p_noise=noise, seed=document_seed,
                             oracle_boundary=(mode == "teacher_forcing"))
        predicted = [tuple(row) for row in result["predictions"]]
        predictions.append(predicted)
        if not set(COUNTERS).issubset(result["counters"]):
            raise ValueError("Decoder omitted required EOS/fallback counters")
        counts.update(checked_counts(result["counters"], "counters"))
        observed = result.get("diagnostics")
        if not isinstance(observed, dict) or not set(DIAGNOSTICS).issubset(observed):
            raise ValueError("Decoder diagnostics absent/incomplete; use the updated v1 decoder, not fabricated zero counters")
        for name, value in observed.items():
            if isinstance(value, dict):
                histograms[name].update(checked_counts(value, f"diagnostics.{name}"))
            else:
                diagnostics.update(checked_counts({name: value}, "diagnostics"))
        words.update(row[0] for row in predicted if row[0] is not None)
        roles.update(row[1] for row in predicted if row[1] is not None)
        if result["steps"] != len(predicted):
            raise ValueError("Decoder step count does not match predictions")
        steps += result["steps"]
        if index < 3:
            raw.append({"document_index0": index, "source_sentence_index0": selections[index]["source_sentence_index0"],
                        "gold": gold[index], "predictions": predicted, "steps": result["steps"],
                        "counters": result["counters"], "diagnostics": observed})
    if steps <= 0:
        raise ValueError("Decoder performed no steps")
    denominators = {k: len(documents) if k in ("premature_eos", "missing_eos", "invalid_eos_attempt") else steps
                    for k in counts}
    rates = {k + "_rate": counts[k] / denominators[k] for k in counts}
    diagnostic_denominators = {name: steps for name in diagnostics}
    for name in ("significant_events", "noise_eligible"):
        diagnostic_denominators[name] = diagnostics["transition_calls"]
    diagnostic_denominators["noise_applied"] = diagnostics["noise_eligible"]
    diagnostic_rates = {name + "_rate": value / diagnostic_denominators[name] if diagnostic_denominators[name] else 0.0
                        for name, value in diagnostics.items()}
    b_votes = {b: diagnostics["b_votes_valid_" + b] for b in ("EOS", "BOUNDARY", "NONE")}
    valid_queries = sum(b_votes.values())
    return {"metrics": {**retrieval_metrics(gold, predictions),
                        "unique_predicted_tokens": len(words), "unique_predicted_roles": len(roles)},
            "gamma": decoder.gamma,
            "neighbor_cache": {"capacity": decoder.memory.neighbor_cache_capacity,
                               "hits": decoder.memory.neighbor_cache_hits - cache_hits,
                               "misses": decoder.memory.neighbor_cache_misses - cache_misses},
            "b_votes_when_valid_eos": {"queries": valid_queries, "counts": b_votes, "zero_denominator": valid_queries == 0,
                                       "shares": {b: n / valid_queries if valid_queries else 0.0 for b, n in b_votes.items()}},
            "counters": dict(counts), "rates": rates, "rate_denominators": denominators,
            "diagnostics": dict(diagnostics), "diagnostic_rates": diagnostic_rates,
            "diagnostic_rate_denominators": diagnostic_denominators,
            "diagnostic_histograms": {k: dict(v) for k, v in histograms.items()},
            "predicted_token_histogram": dict(words), "predicted_role_histogram": dict(roles),
            "steps": steps, "documents": len(documents), "split": "dev" if split_id == 1 else "test",
            "raw_first3_documents": raw, "gold_rows_including_EOS": sum(map(len, gold)),
            "a_empty_fallback_limit_ok": rates["a_empty_fallback_rate"] <= 0.05,
            "missing_eos_acceptance_ok": rates["missing_eos_rate"] < 0.15,
            "retrieval_seconds": perf_counter() - started}


def numeric_fields(value, prefix=""):
    """Flatten scalar telemetry, including every training epoch/history."""
    result = {}
    if isinstance(value, dict):
        for name, child in value.items():
            result.update(numeric_fields(child, f"{prefix}.{name}" if prefix else str(name)))
    elif isinstance(value, (list, tuple, np.ndarray)):
        for index, child in enumerate(value):
            result.update(numeric_fields(child, f"{prefix}[{index}]"))
    elif isinstance(value, (Real, np.bool_)):
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite summary field: {prefix}")
        result[prefix] = float(value)
    return result


def summary_values(record):
    values = {**record["metrics"], **record["counters"], **record["rates"]}
    for name in ("diagnostics", "diagnostic_rates", "shares", "memory_telemetry", "dataset_statistics",
                 "b_votes_when_valid_eos", "neighbor_cache"):
        values.update(numeric_fields(record.get(name, {}), name))
    for name in ("N_mem", "steps", "documents", "gold_rows_including_EOS", "retrieval_seconds",
                 "a_empty_fallback_limit_ok", "missing_eos_acceptance_ok", "checkpoint_pass"):
        if name in record:
            values[name] = float(record[name])
    values.update(numeric_fields(record["thresholds"], "thresholds"))
    return values


def summarize(records, paired=True):
    groups, lookup = defaultdict(dict), {}
    for record in records:
        group = tuple(record[k] for k in ("automaton", "baseline", "p_noise", "mode", "gamma"))
        if record["seed"] in groups[group]:
            raise ValueError(f"Duplicate seed record: {group}, {record['seed']}")
        groups[group][record["seed"]] = record
        lookup[(*group, record["seed"])] = record
    summaries = []
    for (automaton, baseline, noise, mode, gamma), by_seed in groups.items():
        summary = {"automaton": automaton, "baseline": baseline, "p_noise": noise, "mode": mode, "gamma": gamma,
                   "statistics": aggregate_seeds({s: summary_values(r) for s, r in by_seed.items()}, bootstrap_n=10000, bootstrap_seed=2025),
                   "separation_failed_seeds": [s for s, r in by_seed.items() if r["thresholds"]["separation_failed"]],
                   "fallback_limit_failed_seeds": [s for s, r in by_seed.items() if not r["a_empty_fallback_limit_ok"]],
                   "missing_eos_acceptance_failed_seeds": [s for s, r in by_seed.items() if not r["missing_eos_acceptance_ok"]]}
        if paired:
            deltas = {seed: {"delta_Acc_joint_vs_pos_idx": r["metrics"]["Acc_joint"] -
                            lookup[automaton, "pos_idx", noise, mode, gamma, seed]["metrics"]["Acc_joint"]}
                      for seed, r in by_seed.items()}
            summary["paired_delta"] = aggregate_seeds(deltas, bootstrap_n=10000, bootstrap_seed=2025)
        if all("checkpoint_pass" in r for r in by_seed.values()):
            summary["checkpoint_failed_seeds"] = [s for s, r in by_seed.items() if not r["checkpoint_pass"]]
        summaries.append(summary)
    return summaries


def training_summaries(training):
    groups = defaultdict(dict)
    for row in training:
        telemetry = dict(row["telemetry"])
        if "train_predicted_role_counts" in telemetry:
            # Absent histogram categories really have zero observations. Do not
            # zero-fill missing loss/norm fields, which would hide missing data.
            observed = checked_counts(telemetry["train_predicted_role_counts"], "train_predicted_role_counts")
            if set(observed) - set(ROLES):
                raise ValueError("Unexpected trained-automaton role label")
            telemetry["train_predicted_role_counts"] = {role: observed.get(role, 0) for role in ROLES}
        groups[row["automaton"]][row["seed"]] = numeric_fields({"telemetry": telemetry, "seconds": row["seconds"]})
    return [{"automaton": name, "statistics": aggregate_seeds(rows, bootstrap_n=10000, bootstrap_seed=2025)}
            for name, rows in groups.items()]


def save_csv(path, report):
    temporary = path.with_name(path.name + ".tmp")
    fields = ["scope", "automaton", "baseline", "p_noise", "mode", "gamma", "metric", "mean", "std",
              "ci95_low", "ci95_high", "seed42", "seed43", "seed44"]
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for scope, summaries in (("test", report["aggregates"]),
                                 ("test_gamma20", report["gamma20_aggregates"]),
                                 ("validation", report["validation_aggregates"]),
                                 ("training", report["training_aggregates"])):
            for summary in summaries:
                group = {name: summary.get(name, "") for name in ("automaton", "baseline", "p_noise", "mode", "gamma")}
                for kind in ("statistics", "paired_delta"):
                    for name, stats in summary.get(kind, {}).get("metrics", {}).items():
                        writer.writerow({"scope": scope, **group, "metric": name,
                                         "mean": stats["mean"], "std": stats["std"],
                                         "ci95_low": stats["ci95"][0], "ci95_high": stats["ci95"][1],
                                         **{f"seed{s}": stats["by_seed"][str(s)] for s in SEEDS}})
    temporary.replace(path)


def save_table(path, report):
    temporary = path.with_name(path.name + ".tmp")
    group_fields = ("automaton", "baseline", "p_noise", "mode", "gamma")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(*group_fields, *TABLE_METRICS))
        writer.writeheader()
        summaries = report["aggregates"] + report["gamma20_aggregates"]
        for summary in sorted(summaries, key=lambda row: tuple(row[k] for k in group_fields)):
            row = {k: summary[k] for k in group_fields}
            for name in TABLE_METRICS:
                stats = summary["statistics"]["metrics"][name]
                row[name] = (f"{stats['mean']:.8f} +/- {stats['std']:.8f} "
                             f"[{stats['ci95'][0]:.8f}, {stats['ci95'][1]:.8f}]")
            writer.writerow(row)
    temporary.replace(path)


def frozen_fingerprint(decoder):
    digest = hashlib.sha256()
    arrays = list(decoder.memory._key_arrays())
    for owner in (decoder.vectors, decoder.automaton, decoder.key_function):
        arrays.extend(value for _, value in sorted(vars(owner).items()) if isinstance(value, np.ndarray))
    for array in arrays:
        if array.flags.writeable:
            raise ValueError("Memory, automaton and fixed vectors must stay frozen during voting comparison")
        digest.update(encoded((array.shape, str(array.dtype))).encode("ascii"))
        digest.update(np.ascontiguousarray(array).tobytes())
    table = getattr(decoder.automaton, "table", None)
    if table is not None:
        digest.update(encoded([[state, cls, table[state, cls]] for state, cls in sorted(table)]).encode("utf-8"))
    digest.update(encoded({"predicates": decoder.valency.predicates,
                           "fallback": decoder.valency.fallback}).encode("utf-8"))
    return {"arrays_sha256": digest.hexdigest(), "training_updates": getattr(decoder.automaton, "updates", 0)}


def verify_memory(memory, expected, dimension, telemetry):
    keys = memory.keys
    if isinstance(keys, _SparseKeys):
        arrays = (keys.data, keys.indices, keys.indptr)
    elif isinstance(keys, np.ndarray):
        arrays = (keys,)
    else:
        raise ValueError("Memory keys must be dense NumPy or exact NumPy sparse rows")
    if (telemetry["N_mem"] != expected or len(memory.records) != expected
            or keys.shape != (expected, dimension) or arrays[0].dtype != np.dtype("float64")
            or any(array.flags.writeable for array in arrays)):
        raise ValueError("Memory must retain every position/EOS with immutable float64, correctly dimensioned keys (including CSR data/indices/indptr)")
    if telemetry["K_mem"] != 32 or telemetry["gamma"] != 10:
        raise ValueError("Fixed retrieval K=32/gamma=10 must not change")
    return {"distinct_raw_lemma_UPOS_including_EOS": len({(r.token.lemma, r.token.upos) for r in memory.records}),
            "distinct_raw_lemma_UPOS_excluding_EOS": len({(r.token.lemma, r.token.upos) for r in memory.records if r.boundary != "EOS"}),
            "distinct_encoded_concepts_including_NONE_OTHER_EOS": len({r.concept for r in memory.records}),
            "verified_key_bytes": sum(array.nbytes for array in arrays), "verified_keys_immutable": True,
            "verified_EOS_records": sum(r.boundary == "EOS" for r in memory.records)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=setup_data.CONFIG)
    parser.add_argument("--annotation-cache", type=Path, default=CACHE / "annotated_ud2000.json")
    parser.add_argument("--output", type=Path, default=CACHE / "baseline_ud2000_results.json")
    parser.add_argument("--csv-output", type=Path, help="Default: --output with .csv suffix")
    parser.add_argument("--table-output", type=Path, help="Default: --output stem plus _table.csv")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--annotate-only", action="store_true", help="Populate/verify annotation cache, then exit without fitting or evaluating")
    phase.add_argument("--require-cache", action="store_true", help="Benchmark from verified cache only; never allocate Stanza")
    parser.add_argument("--use-idf", action="store_true", help="v1.0.1: IDF-weighted Top-K votes, gamma10 only (gamma20 suppressed); default off keeps v1.0 bit-reproducible")
    parser.add_argument("--use-eos-gate", action="store_true", help="v1.0.2: soft log-scale EOS vote penalty exp(-3.0*frac) on S_w/S_b before eos_vote; default off keeps v1.0/v1.0.1 bit-reproducible")
    for split, count in zip(SPLITS, (2000, 400, 400)):
        parser.add_argument("--" + split + "-count", type=int, default=count)
    parser.add_argument("--min-tokens", type=int, default=None, help="Optional source integer-token filter; disabled by default")
    parser.add_argument("--max-tokens", type=int, default=None, help="Optional source integer-token filter; never truncates")
    args = parser.parse_args(argv)
    args.config, args.output = args.config.resolve(), args.output.resolve()
    args.annotation_cache = args.annotation_cache.resolve()
    args.csv_output = (args.csv_output or args.output.with_suffix(".csv")).resolve()
    args.table_output = (args.table_output or args.output.with_name(args.output.stem + "_table.csv")).resolve()
    if (min(getattr(args, s + "_count") for s in SPLITS) < 1
            or any(x is not None and x < 1 for x in (args.min_tokens, args.max_tokens))
            or (args.min_tokens is not None and args.max_tokens is not None and args.min_tokens > args.max_tokens)):
        parser.error("Counts must be positive; optional token bounds must be positive and ordered")
    if len({args.config, args.output, args.annotation_cache, args.csv_output, args.table_output}) != 5:
        parser.error("Config, annotation cache, JSON results, and both CSV outputs must be distinct paths")
    if any(p.name in {"annotated_subset.json", "baseline_results.json", "baseline_results.csv"}
           for p in (args.annotation_cache, args.output, args.csv_output, args.table_output)):
        parser.error("Original smoke artifacts are protected; use the new ud2000 artifact names")
    directory(args.annotation_cache.parent)
    config = setup_data.load_config(args.config)
    if args.annotate_only:
        # Do not open/overwrite benchmark results in the annotation process.
        _, corpus = annotated_subset(args, config)
        print(encoded({"status": "annotation_complete", "cache_path": corpus["cache_path"],
                       "cache_sha256": corpus["cache_sha256"], "cache_status": corpus["cache_status"],
                       "sources": corpus["metadata"]["sources"], "seconds": corpus["seconds"]}), flush=True)
        return
    if any(name == "stanza" or name.startswith("stanza.") for name in sys.modules):
        raise RuntimeError("Benchmark must start in a separate process without Stanza resident; use --require-cache")
    directory(args.output.parent)
    directory(args.csv_output.parent)
    directory(args.table_output.parent)
    started = perf_counter()
    retained = []
    report = {"status": "running", "scope": "isolated v1 UD EWT 2.15 source-sentence subset rerun, not the full UD corpus",
              "started_utc": datetime.now(timezone.utc).isoformat(), "arguments": vars(args),
              "use_idf": args.use_idf,
              "use_eos_gate": args.use_eos_gate,
              "seeds": SEEDS, "noise_levels": NOISES, "baselines": BASELINES, "records": [],
              "validation": [], "collisions": [], "automaton_training": [], "memory_builds": [],
              "memory_preflight": [], "gamma20_records": [], "gamma20_aggregates": [],
              "source_sha256": {str(p.relative_to(ROOT)): setup_data.digest(p) for p in
                                (Path(__file__), *(ROOT / "ziwago/v1_spec" / name for name in
                                 ("state.py", "memory.py", "decoder.py", "metrics.py")),
                                 *(ROOT / "ziwago/v1_spec/assets" / name for name in
                                   ("t_manual_v1.0.csv", "valency_v1.0.yaml")),
                                 ROOT / "docs/PROTOCOL_V1.0.md")},
              "execution": {"resource_usage": "not measured here; obtain actual numbers from outer limited_run",
                            "required_launcher": "tools/limited_run.py", "annotation_process_separate": True,
                            "benchmark_stanza_imported": False, "evaluation_reuse": "none"},
              "protocol": {"collision_pairs": "ONE-STEP LABEL equivalence: identical full gold next tuple (w,r,c,b); inequality is negative. Retrieval-label equivalence, NOT human-verified semantic equivalence.",
                           "prefix_selection": "natural unmodified nonempty prefixes from two DIFFERENT selected source sentences; terminal prefixes with EOS next allowed; deterministic source/length round-robin anchors; no vector scores",
                           "pair_deduplication": "unordered surface-prefix SHA256 pair; identical surface endpoints excluded; unique across both classes; endpoints may recur but duplicate pairs never count twice",
                           "negative_matching": "same prefix length first across the full candidate pool; different lengths only if necessary",
                           "collision_replay": "gold role/concept through the automaton; delayed boundary reset; cache one key per required (document,prefix_length), replay each source once; thresholds ONLY dev, unchanged test",
                           "memory_preflight": "first100 dev queries in source/token order, teacher_forcing/noise0/gamma10, including EOS; gold_in_topk counts known and NONE/OTHER gold concepts; other_none_frac counts all actual32 neighbors/query",
                           "gamma20_policy": "if ANY of24 seed/automaton/baseline preflights has gold_in_topk>.7 AND other_none_frac>.5, run one full144-record gamma20 sweep on SAME frozen memory/MLP/vectors without retraining/rebuilding; reuse gamma-independent collision thresholds; separate seed summaries",
                           "neighbor_cache": "exact float64 query bytes -> immutable top32 indices/similarities, bounded LRU256; fresh gamma-dependent votes on every call; no approximate retrieval",
                           "idf_v101": "use_idf=True multiplies each field vote by idf_x(a)=log(N_mem/(1+freq_x(a))) from built train records BEFORE sorting; neighbors/similarities, collision keys and thresholds unchanged; gamma10 only (gamma20 suppressed and reported); use_idf=False is bit-identical v1.0",
                           "eos_gate_v102": "use_eos_gate=True penalizes EOS votes BEFORE eos_vote fixation: frac=1 if state.predicate is None else 1-|required intersect filled|/|required| from valency_v1.0; S_w(EOS) and S_b(EOS) multiplied by exp(-3.0*frac), i.e. additive -3.0*frac in log-vote space (v2.0 formula 14-5 semantics S=log p); raw -3.0 measured a no-op (median S_w(EOS)=309676, S_b(EOS)=20473; 0/74 argmax flips on 20 dev docs, probe_v102_scale2.log) so log scale was chosen by owner; prediction[0]/[3] recomputed by stable re-sort (tie-break preserved); soft, never -inf; neighbors/similarities/roles/concepts unchanged; diagnostics eos_gate_penalized_steps/eos_gate_flip_w/eos_gate_flip_b emitted only when flag on; use_eos_gate=False is bit-identical v1.0/v1.0.1; v1.0.2 runs use_idf=True (gamma20 suppressed)",
                           "gamma_fields": "memory_telemetry.gamma is the fixed PRIMARY default10; each evaluation record.gamma is the actual voting gamma10 or20",
                           "noise": "known transition concept -> OTHER only; labels and once-built memory unchanged",
                           "collision_masks": "default_rng([seed,split_id,document_index0]); one uniform per actual source token shared by all endpoints, baselines and noise levels",
                           "split_ids": {"dev": 1, "test": 2}, "zero_norm_cosine": 0.0,
                           "decoder_seed": "SeedSequence([experiment_seed,split_id,document_index0]); independent documents, paired across groups",
                           "legacy": "local fixed legacy positional formula; 64->8192; fixed seed query, no target lookahead; not parameter-matched to 128-D A/B/C; exact immutable float64 CSR permitted",
                           "teacher_forcing": "input token only; roles always voted; oracle_boundary=True; full source including EOS",
                           "autonomous": "oracle_boundary=False; L_max=32 unchanged, no gold truncation or failing-document exclusion",
                           "EOS_gate": "active for every baseline/mode; missing_eos < 0.15 acceptance measured on every full test evaluation, never enforced by altering output",
                           "checkpoint_criterion": "validation manual A teacher_forcing, each noise/seed: separation AND ((Acc_w>=.35 AND Acc_r>=.55 AND Acc_c>=.30 AND Acc_b>=.80) OR Acc_joint>=.08); test never tunes; failures do not stop the sweep",
                           "separation": "existing calibrate_collisions convention unchanged: separation_failed iff tau_eq >= tau_diff",
                           "rate_denominators": {"a_empty_fallback": "steps", "EOS_counters": "documents (events/document, may exceed 1)",
                                                 "diagnostics_default": "steps", "significant_events/noise_eligible": "transition_calls", "noise_applied": "noise_eligible", "zero_denominator": "rate 0; raw denominator explicitly logged"},
                           "shares_denominator": "OTHER/NONE: parsed tokens excluding EOS; lemma OOV: content UPOS tokens",
                           "unique_prediction_counts": "union of non-None predicted token/role labels over ALL selected documents including EOS; not sum of per-document unique counts",
                           "EOS_policy": "one/cache document and one/API memory/gold/transitions; strip only synthetic cache EOS before APIs",
                           "summary": "all metrics/counters/rates, unique labels, memory/dataset telemetry and training histories; mean, sample std, bootstrap ci95 over seeds42/43/44, never over duplicate pairs"}}
    try:
        documents, report["corpus"] = annotated_subset(args, config)
        vocabulary = Vocabulary(documents["train"])
        report["vocabulary"] = {"concepts": vocabulary.concepts, "words": vocabulary.words}
        shares = {s: vocabulary.shares(documents[s]) for s in SPLITS}
        stats = dataset_statistics(documents, vocabulary, report["corpus"]["parsed"], config["L_max"])
        report["dataset_statistics"] = stats
        expected = stats["train"]["tokens_including_EOS"]
        report["N_mem_including_EOS"] = expected
        print(encoded({"event": "dataset_statistics", "splits": stats, "N_mem_including_EOS": expected}), flush=True)
        pairs = {s: collision_pairs(documents[s], report["corpus"]["parsed"][s], vocabulary) for s in ("dev", "test")}
        report["pair_manifests"] = pairs
        report["pair_statistics"] = {s: pair_statistics(p) for s, p in pairs.items()}
        report["pair_manifests_sha256"] = fingerprint(pairs)
        gold = {s: [gold_fields(doc, vocabulary) for doc in documents[s]] for s in ("dev", "test")}
        transitions = training_transitions(documents["train"], vocabulary)
        for seed in SEEDS:
            vectors = FixedVectors(vocabulary, seed)
            for name in ("manual", "trained"):
                tick = perf_counter()
                automaton = ManualAutomaton() if name == "manual" else TrainedAutomaton(vectors)
                fit = {"trained": False} if name == "manual" else automaton.fit(transitions)
                training = {"seed": seed, "automaton": name, "telemetry": fit, "seconds": perf_counter() - tick}
                report["automaton_training"].append(training)
                print(encoded({"event": "automaton_training", **training}), flush=True)
                for baseline in BASELINES:
                    key = LegacyPositionalKey(vectors) if baseline == "pos_idx" else lambda state, b=baseline: state.key(b)
                    tick = perf_counter()
                    memory = Memory.build(documents["train"], vectors, automaton, key)
                    telemetry = memory.telemetry()
                    telemetry.update(verify_memory(memory, expected, 8192 if baseline == "pos_idx" else 128, telemetry))
                    if telemetry["verified_EOS_records"] != len(documents["train"]):
                        raise ValueError("Memory must contain exactly one EOS per selected source document")
                    report["memory_builds"].append({"seed": seed, "automaton": name, "baseline": baseline, "telemetry": telemetry, "seconds": perf_counter() - tick})
                    decoder = Decoder(memory, vectors, automaton, key, baseline, use_idf=args.use_idf,
                                      use_eos_gate=args.use_eos_gate)
                    preflight = memory_preflight(decoder, documents["dev"], gold["dev"], seed, report["corpus"]["parsed"]["dev"])
                    frozen = frozen_fingerprint(decoder)
                    preflight.update(seed=seed, automaton=name, baseline=baseline, memory_telemetry=telemetry,
                                     frozen_memory_model=frozen)
                    report["memory_preflight"].append(preflight)
                    print(encoded({"event": "memory_preflight", **{k: v for k, v in preflight.items() if k != "raw_queries"}}), flush=True)
                    retained_group = {"decoder": decoder, "frozen": frozen, "conditions": []}
                    retained.append(retained_group)
                    save(args.output, report)
                    for noise in NOISES:
                        tick = perf_counter()
                        scores = {s: collision_scores(documents[s], pairs[s], vectors, automaton, key, noise, seed, i)
                                  for i, s in enumerate(("dev", "test"), 1)}
                        thresholds = calibrate_collisions(*scores["dev"])
                        collisions = collision_metrics(*scores["test"], thresholds)
                        collision_id = len(report["collisions"])
                        report["collisions"].append({"seed": seed, "automaton": name, "baseline": baseline, "p_noise": noise,
                                                     "thresholds": thresholds, "metrics": collisions,
                                                     "raw": {s: {"eq": eq, "diff": diff} for s, (eq, diff) in scores.items()},
                                                     "seconds": perf_counter() - tick})
                        shared = {"seed": seed, "automaton": name, "baseline": baseline, "p_noise": noise,
                                  "N_mem": expected, "shares": shares, "thresholds": thresholds,
                                  "collision_id": collision_id, "memory_telemetry": telemetry, "dataset_statistics": stats}
                        retained_group["conditions"].append((shared, collisions))
                        if name == "manual" and baseline == "A":
                            validation = evaluate(decoder, documents["dev"], gold["dev"], "teacher_forcing", noise, seed,
                                                  report["corpus"]["parsed"]["dev"], split_id=1)
                            validation.update(shared, mode="teacher_forcing", oracle_boundary=True)
                            validation["metrics"].update(collision_metrics(*scores["dev"], thresholds))
                            validation["checkpoint_pass"] = checkpoint_criterion(validation["metrics"], thresholds)
                            report["validation"].append(validation)
                            print(encoded({"event": "validation_checkpoint", **validation}), flush=True)
                        for mode in MODES:
                            record = evaluate(decoder, documents["test"], gold["test"], mode, noise, seed, report["corpus"]["parsed"]["test"])
                            record.update(shared, mode=mode, oracle_boundary=(mode == "teacher_forcing"))
                            record["metrics"].update(collisions)
                            report["records"].append(record)
                            report["elapsed_seconds"] = perf_counter() - started
                            save(args.output, report)
                            print(encoded({"event": "test_record", **{k: record[k] for k in
                                          ("seed", "automaton", "baseline", "p_noise", "mode", "gamma", "metrics", "counters", "rates", "diagnostics", "retrieval_seconds")}}), flush=True)
                    if frozen_fingerprint(decoder) != frozen:
                        raise ValueError("The primary evaluation changed frozen memory/model arrays or training updates")
                    del decoder, memory, key
        report["top3_s_w_examples"] = {
            "seed": SEEDS[0], "automaton": "manual", "baseline": "A",
            "use_idf": args.use_idf, "use_eos_gate": args.use_eos_gate,
            "mode": "teacher_forcing", "p_noise": 0.0, "split": "dev",
            "documents": top3_examples(retained[0]["decoder"], documents["dev"], gold["dev"],
                                       report["corpus"]["parsed"]["dev"], SEEDS[0])}
        triggers = [{k: p[k] for k in ("seed", "automaton", "baseline", "gold_in_topk", "other_none_frac")}
                    for p in report["memory_preflight"] if p["gamma20_trigger"]]
        run_gamma20 = bool(triggers) and not (args.use_idf or args.use_eos_gate)
        report["gamma20_comparison"] = {"triggered": run_gamma20, "trigger_groups": triggers,
                                        "status": ("not_run_idf_gamma10_only" if (args.use_idf or args.use_eos_gate)
                                                   else "running" if triggers else "not_run_threshold_not_met"),
                                        "suppressed_for_idf_gamma10": bool((args.use_idf or args.use_eos_gate) and triggers),
                                        "retrained": False, "memory_rebuilt": False, "frozen_checks": []}
        save(args.output, report)
        if run_gamma20:
            print(encoded({"event": "gamma20_started", "trigger_groups": triggers}), flush=True)
            for group in retained:
                decoder = group["decoder"]
                before = frozen_fingerprint(decoder)
                if before != group["frozen"]:
                    raise ValueError("Retained memory/model differs from the gamma10 evaluation")
                decoder.gamma = 20.0
                for shared, collisions in group["conditions"]:
                    for mode in MODES:
                        record = evaluate(decoder, documents["test"], gold["test"], mode, shared["p_noise"],
                                          shared["seed"], report["corpus"]["parsed"]["test"])
                        record.update(shared, mode=mode, oracle_boundary=(mode == "teacher_forcing"))
                        record["metrics"].update(collisions)
                        report["gamma20_records"].append(record)
                        report["elapsed_seconds"] = perf_counter() - started
                        save(args.output, report)
                        print(encoded({"event": "test_record", **{k: record[k] for k in
                                      ("seed", "automaton", "baseline", "p_noise", "mode", "gamma", "metrics", "counters", "rates", "diagnostics", "retrieval_seconds")}}), flush=True)
                after = frozen_fingerprint(decoder)
                if after != before:
                    raise ValueError("Gamma20 changed frozen memory/model arrays or training updates")
                report["gamma20_comparison"]["frozen_checks"].append({
                    **{k: shared[k] for k in ("seed", "automaton", "baseline")}, "before": before, "after": after})
            report["gamma20_comparison"]["status"] = "complete"
            report["gamma20_aggregates"] = summarize(report["gamma20_records"])
        expected_records = len(SEEDS) * 2 * len(BASELINES) * len(NOISES) * len(MODES)
        if (len(report["records"]) != expected_records or len(report["validation"]) != len(SEEDS) * len(NOISES)
                or len(report["memory_preflight"]) != len(SEEDS) * 2 * len(BASELINES)
                or len(report["gamma20_records"]) != (expected_records if run_gamma20 else 0)):
            raise ValueError("Incomplete sweep: expected 144 main records, 9 checkpoints, 24 preflights, and conditional 144 gamma20 records")
        report["aggregates"] = summarize(report["records"])
        report["validation_aggregates"] = summarize(report["validation"], paired=False)
        report["training_aggregates"] = training_summaries(report["automaton_training"])
        report["acceptance"] = {"evaluated_test_records": len(report["records"]),
                                "missing_eos_failed_record_indices": [i for i, r in enumerate(report["records"]) if not r["missing_eos_acceptance_ok"]],
                                "validation_checkpoint_pass_by_noise_seed": [{"seed": r["seed"], "p_noise": r["p_noise"], "pass": r["checkpoint_pass"]} for r in report["validation"]],
                                "test_used_for_tuning": False}
        save_csv(args.csv_output, report)
        save_table(args.table_output, report)
        report["csv_output"] = {"path": str(args.csv_output), "sha256": setup_data.digest(args.csv_output)}
        report["table_output"] = {"path": str(args.table_output), "sha256": setup_data.digest(args.table_output),
                                  "cell_format": "mean +/- sample_std [seed_bootstrap_95%CI_low, high]",
                                  "metrics": TABLE_METRICS}
        report["status"] = "complete"
    except Exception as error:
        report["status"], report["error"] = "failed", {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        report["elapsed_seconds"] = perf_counter() - started
        save(args.output, report)
        print(f"{report['status']}: {args.output}", flush=True)


if __name__ == "__main__":
    main()
