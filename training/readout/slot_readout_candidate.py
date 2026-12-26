#!/usr/bin/env python3
"""Fit an isolated SLL projector candidate from a bundle-bound live capture.

`capture` requires the newer slot runtime and a real slot bundle. It performs
read-only transactional forwards after importing verified slots. `fit` requires
a capture emitted by that command and exact source bundle hash, uses no full
organism, and writes a *candidate-only* artifact, not a loadable slot/bundle.
Old free-floating capture.v1 caches are rejected: seed and topology do not
prove captured features correspond to a trained bundle's representation.
For expensive capture on Windows use tools/limited_run.py.
"""
from __future__ import annotations

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cognition.language.external_readout_methods import METHODS, fit_method
from ziwago.cognition.language.role_vsa import operator_sha256
from tools.benchmark_external_readout import score

CAPTURE_FORMAT = "ziwago.bundle-bound-readout-capture.v1"
CANDIDATE_FORMAT = "ziwago.external-readout-candidate.v1"
BUNDLE_FORMAT = "ziwago.slot-bundle.v1"


def example_id(split, branch, pair, prompt_sha256):
    """Stable identity includes the original prompt hash, not merely the pair.

    Role reversal may reuse a pair name; distinct prompt hashes remain separate
    examples. Hashes identify rows, never enter decoder features or logits.
    """
    return hashlib.sha256(json.dumps([split, branch, pair, prompt_sha256],
                           ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def sha_file(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sha_tensor(t):
    t = t.detach().cpu().contiguous()
    digest = hashlib.sha256(str((tuple(t.shape), str(t.dtype))).encode("ascii"))
    # View bytes (also supports bfloat16, which NumPy cannot natively express).
    digest.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def payload_values(slot):
    payload = slot.get("payload", {})
    keys, values = payload.get("paths"), payload.get("values")
    if (payload.get("runtime_version") != 1 or not isinstance(keys, (list, tuple))
            or not isinstance(values, (list, tuple)) or len(keys) != len(values)):
        raise ValueError("Bad source decoder payload shape")
    if any(not isinstance(path, (list, tuple)) or not path or
           any(not isinstance(k, str) or not k for k in path) for path in keys):
        raise ValueError("Bad source decoder payload path")
    paths = [tuple(k) for k in keys]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate source decoder payload path")
    return dict(zip(paths, values))


def decoder_from_bundle(bundle):
    """Use native Coincidence decoder transform and the slot's exact W/map."""
    if (not isinstance(bundle, dict) or bundle.get("format") != BUNDLE_FORMAT
            or bundle.get("role_operator_sha256") != operator_sha256()):
        raise ValueError("Unsupported slot bundle or role-VSA identity")
    topology = bundle.get("topology")
    if (not isinstance(topology, dict) or any(type(topology.get(k)) is not int or topology[k] <= 0
              for k in ("columns", "neurons_per_column"))):
        raise ValueError("Invalid source topology")
    slot = bundle["slots"]["decoder_sll"]
    manifest = slot.get("manifest", {})
    if (manifest.get("slot_id") != "decoder_sll" or manifest.get("topology") != topology
            or manifest.get("role_vsa_sha") != operator_sha256()
            or tuple(manifest.get("binding_slice", ())) != (128, 384)):
        raise ValueError("Source decoder manifest contradicts the bundle/native binding")
    layout = manifest.get("sll", {})
    if (layout.get("sll_architecture_id") != CoincidenceLanguageLoop.ARCHITECTURE
            or layout.get("d_features") != 516):
        raise ValueError("This candidate trainer supports native 516-D Coincidence SLL only")
    values = payload_values(slot)
    width = topology["neurons_per_column"]
    loop = CoincidenceLanguageLoop(SimpleNamespace(n_in=64, n_columns=topology["columns"],
                                                     neurons_per_column=width))
    ids, token_to_col, weight = (values.get((k,)) for k in ("token_ids", "token_to_col", "w_projector"))
    if (not isinstance(ids, list) or len(ids) < 2 or any(type(t) is not int or t < 0 for t in ids)
            or len(set(ids)) != len(ids) or token_to_col != {t: i for i, t in enumerate(ids)}
            or not torch.is_tensor(weight) or not weight.is_floating_point()
            or tuple(weight.shape) != (loop.d_features, len(ids)) or not torch.isfinite(weight).all()):
        raise ValueError("Invalid native decoder vocabulary or projector")
    loop.token_ids = list(ids)
    loop.token_to_col = dict(token_to_col)
    loop.w_projector = weight.detach().cpu().clone()
    if ("decoder_axis",) in values:
        loop.set_decoder_axis(values[("decoder_axis",)])
    for key, shape in (("mesh_vector_encoder", (width, loop.mesh_vector_dim)),
                       ("temporal_encoder", (loop.mesh_vector_dim, loop.latent_populations))):
        tensor = values.get((key,))
        if not torch.is_tensor(tensor) or tuple(tensor.shape) != shape or not torch.isfinite(tensor).all():
            raise ValueError(f"Missing/incompatible source {key}")
    # Hash only decoder parameters for precise capture identity. Full bundle
    # SHA separately pins all other slot tensors, not just seed/topology.
    identity = {"architecture_id": loop.architecture_id, "topology": topology,
                "role_operator_sha256": operator_sha256(),
                "tokenizer_sha256": manifest.get("tokenizer_sha256"),
                "token_ids": ids, "projector_sha256": sha_tensor(weight),
                "decoder_axis_sha256": (sha_tensor(loop.decoder_axis)
                                        if getattr(loop, "decoder_axis", None) is not None else None),
                "mesh_encoder_sha256": sha_tensor(values[("mesh_vector_encoder",)]),
                "temporal_encoder_sha256": sha_tensor(values[("temporal_encoder",)])}
    return loop, identity


def read_bundle(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def capture_bundle(bundle_path, *, seed, device):
    # Imported lazily: fit needs only the supplied capture and native decoder.
    from tools.train_kaggle_pack import (build_organism, load_corpus_rows,
                                         _forward_once, zonal_spike_stats)
    from ziwago.organism.slot_package import (SlotPackage, import_slot, verify_manifest,
                                               full_organism_fingerprint, _payload_sha256)
    bundle_sha = sha_file(bundle_path)
    bundle = read_bundle(bundle_path)
    source_loop, identity = decoder_from_bundle(bundle)
    topology = identity["topology"]
    core = build_organism(ROOT, seed, topology["columns"], topology["neurons_per_column"], device)
    try:
        if set(bundle["slots"]) != {f"cortex/{z}" for z in range(topology["columns"])} | {
                "mesh", "decoder_sll", "chemistry_profile", "memory_ca3"}:
            raise ValueError("Capture requires the known complete v1 slot inventory")
        # All manifest checks BEFORE changing the private experimental receiver.
        packages = {key: SlotPackage.from_dict(value) for key, value in bundle["slots"].items()}
        for key, package in packages.items():
            if key != package.manifest.get("slot_id"):
                raise ValueError("Slot key disagrees with manifest")
            verify_manifest(package, core)
            if package.manifest.get("payload_sha256") != _payload_sha256(package):
                raise ValueError(f"Slot {key} has a different payload digest")
        for key in sorted(packages):
            import_slot(core, packages[key], freeze_internal_warmup=False)
        loop = core.spiking_language_loop
        def check_decoder():
            actual_axis = getattr(loop, "decoder_axis", None)
            actual = {"architecture_id": loop.architecture_id,
                      "token_ids": list(loop.token_ids), "projector_sha256": sha_tensor(loop.w_projector),
                      "decoder_axis_sha256": sha_tensor(actual_axis) if actual_axis is not None else None,
                      "mesh_encoder_sha256": sha_tensor(loop.mesh_vector_encoder),
                      "temporal_encoder_sha256": sha_tensor(loop.temporal_encoder)}
            if any(actual[k] != identity[k] for k in actual):
                raise ValueError("Imported decoder differs from the source bundle")
            if str(core.tokenizer_sha256) != identity["tokenizer_sha256"]:
                raise ValueError("Imported tokenizer differs from the source decoder")
        check_decoder()
        rows = [r for r in load_corpus_rows(ROOT) if
                (r["split"] == "train16" and r.get("branch") == "shift_on") or r["split"] == "heldout8"]
        features, labels, examples, events = [], [], [], []
        source_fingerprint = full_organism_fingerprint(core)
        start = time.perf_counter()
        for row in rows:
            # Measure fresh-event evidence inside the evaluated state, before
            # evaluation_context restores ephemeral decoder values.
            with core.evaluation_context():
                _, _, out, feature = _forward_once(core, row, row.get("branch") or "shift_on")
                _, spikes, opportunities = zonal_spike_stats(core, out)
                fresh = bool(loop.last_spike_nonzero) and bool(feature.norm() > 0) and spikes > 0
                target = int(core.encode_text(str(row["answer"]))[0])
                if target not in source_loop.token_to_col:
                    raise ValueError("Capture row target not in source decoder vocabulary")
                features.append(feature.detach().cpu().clone())
                labels.append(target)
                events.append(fresh)
                prompt_sha = hashlib.sha256(str(row["prompt"]).encode("utf-8")).hexdigest()
                examples.append({"split": row["split"], "branch": row.get("branch"), "pair": row.get("pair"),
                                 "prompt_sha256": prompt_sha,
                                 "example_id": example_id(row["split"], row.get("branch"), row.get("pair"), prompt_sha),
                                 "target_id": target, "event": fresh, "zonal_spikes": spikes,
                                 "zonal_opportunities": opportunities, "feature_sha256": sha_tensor(feature)})
        check_decoder()
        final_fingerprint = full_organism_fingerprint(core)
        if final_fingerprint != source_fingerprint:
            raise ValueError("Read-only bound capture changed its source state")
        if sha_file(bundle_path) != bundle_sha:
            raise ValueError("Source bundle changed during capture")
        return {"format": CAPTURE_FORMAT, "source_bundle_sha256": bundle_sha,
                "decoder_identity": identity, "seed": seed, "device": str(device),
                "capture_seconds": time.perf_counter() - start,
                "frozen_fingerprint_before": source_fingerprint,
                "frozen_fingerprint_after": final_fingerprint,
                "features": torch.stack(features), "target_ids": torch.tensor(labels),
                "event_mask": torch.tensor(events, dtype=torch.bool), "examples": examples,
                "capture_scope": "read-only after exact slot bundle import; no live learning or warmup"}
    finally:
        core.close()


def validate_capture(capture, bundle_path, identity):
    if (not isinstance(capture, dict) or capture.get("format") != CAPTURE_FORMAT
            or capture.get("source_bundle_sha256") != sha_file(bundle_path)
            or capture.get("decoder_identity") != identity):
        raise ValueError("Capture is not pinned to this exact slot bundle/decoder; recapture required")
    if type(capture.get("seed")) is not int:
        raise ValueError("Readout capture must identify its specific organism seed")
    fp = capture.get("frozen_fingerprint_before")
    if (not isinstance(fp, str) or len(fp) != 64 or any(c not in "0123456789abcdef" for c in fp)
            or fp != capture.get("frozen_fingerprint_after")):
        raise ValueError("Missing or inconsistent read-only capture fingerprints")
    x, y, mask = (capture.get(key) for key in ("features", "target_ids", "event_mask"))
    rows = capture.get("examples")
    if (not torch.is_tensor(x) or x.ndim != 2 or x.shape[1] != 516 or not torch.isfinite(x).all()
            or not torch.is_tensor(y) or y.shape != (len(x),) or y.dtype != torch.long
            or not torch.is_tensor(mask) or mask.shape != y.shape or mask.dtype != torch.bool
            or not isinstance(rows, list) or len(rows) != len(x)):
        raise ValueError("Invalid bound capture shapes")
    keys = set()
    has_identity = [isinstance(row, dict) and ("example_id" in row or "prompt_sha256" in row) for row in rows]
    if any(has_identity) and not all(has_identity):
        raise ValueError("Mixed legacy and prompt-bound capture rows")
    prompt_bound = bool(has_identity) and all(has_identity)
    prompt_hashes = {}
    splits = {("train16", "shift_on"): [], **{("heldout8", b): []
                for b in ("shift_on", "shift_off", "role_reversed")}}
    token_set = set(identity["token_ids"])
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("Invalid example metadata")
        key = (row.get("split"), row.get("branch"), row.get("pair"))
        if (key[:2] not in splits or not isinstance(key[2], str)
                or row.get("target_id") != int(y[i]) or int(y[i]) not in token_set
                or row.get("event") is not bool(mask[i])
                or row.get("feature_sha256") != sha_tensor(x[i])):
            raise ValueError("Capture row identity/hash/label/event/split mismatch")
        if prompt_bound:
            digest = row.get("prompt_sha256")
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(c not in "0123456789abcdef" for c in digest)):
                raise ValueError("Missing valid prompt hash")
            unique = example_id(*key, digest)
            if row.get("example_id") != unique:
                raise ValueError("Capture example_id does not match prompt identity")
            prompt_hashes[i] = digest
        else:
            unique = key
        if unique in keys:
            raise ValueError("Duplicate capture example identity")
        keys.add(unique)
        if bool(mask[i]) and (not int(row.get("zonal_spikes", 0)) > 0 or not bool(x[i].norm() > 0)):
            raise ValueError("Capture has no fresh-event evidence for an event row")
        splits[key[:2]].append(i)
    if len(splits[("train16", "shift_on")]) != 16 or any(len(idx) != 8 for key, idx in splits.items() if key[0] == "heldout8"):
        raise ValueError("Capture does not match fixed train16/heldout8 branch denominators")
    # Prompt-bound records permit shared pair names (role swapping); the
    # actual stimuli must remain disjoint. Legacy rows lack prompt hashes, so
    # conservatively require pair disjointness instead.
    train_idx = splits[("train16", "shift_on")]
    heldout_idx = [i for key,idx in splits.items() if key[0] == "heldout8" for i in idx]
    if prompt_bound:
        if {prompt_hashes[i] for i in train_idx} & {prompt_hashes[i] for i in heldout_idx}:
            raise ValueError("Train/heldout prompt hashes overlap")
    elif {rows[i]["pair"] for i in train_idx} & {rows[i]["pair"] for i in heldout_idx}:
        raise ValueError("Train/heldout pair IDs overlap in legacy capture")
    return {f"{name}/{branch}": (x[idx], y[idx], mask[idx]) for (name, branch), idx in splits.items()}


def fit_candidate(bundle_path, capture_path, *, device, epochs, batch_size, lr, anchor,
                  method="sgd", compare_methods=(), ridge=.1, margin=1., distill=.1,
                  temperature=2., expected_seed=None):
    if method not in METHODS or any(m not in METHODS for m in compare_methods):
        raise ValueError("Unknown readout method")
    bundle_sha, capture_sha = sha_file(bundle_path), sha_file(capture_path)
    loop, identity = decoder_from_bundle(read_bundle(bundle_path))
    capture = torch.load(capture_path, weights_only=True, map_location="cpu")
    datasets = validate_capture(capture, bundle_path, identity)
    if expected_seed is not None and expected_seed != capture["seed"]:
        raise ValueError("Capture belongs to another organism seed")
    loop.w_projector = loop.w_projector.to(device)
    base_scores = {key: score(loop, loop.w_projector, data) for key, data in datasets.items()}
    comparison = {}
    result = None
    # The caller selects the exported method *before* heldout metrics. No
    # automatic selection on heldout labels, and every arm fits only train16.
    for arm in dict.fromkeys((method, *compare_methods)):
        if device.type == "cuda": torch.cuda.synchronize(device)
        start = time.perf_counter()
        fit = fit_method(arm, loop, *datasets["train16/shift_on"], epochs=epochs,
                         batch_size=batch_size, learning_rate=lr, anchor_strength=anchor,
                         ridge=ridge, margin=margin, distill=distill, temperature=temperature,
                         norm_corridor=(1.0, 1.0))
        if device.type == "cuda": torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start
        comparison[arm] = {**fit.report, "fit_seconds": seconds,
                           "scores": {key: score(loop, fit.weights, data) for key, data in datasets.items()}}
        if arm == method:
            result = fit
    if sha_file(bundle_path) != bundle_sha or sha_file(capture_path) != capture_sha:
        raise ValueError("Source changed during candidate fit")
    assert result is not None
    selected = comparison[method]
    return {"format": CANDIDATE_FORMAT, "source_bundle_sha256": bundle_sha,
            "source_capture_sha256": capture_sha, "decoder_identity": identity,
            "receiver_seed": capture["seed"],
            "receiver_state_fingerprint": capture["frozen_fingerprint_before"],
            "slot_id": "decoder_sll", "candidate_projector": result.weights.cpu(),
            "candidate_projector_sha256": sha_tensor(result.weights),
            "learning_rule_id": result.report["learning_rule_id"],
            "live_learning_rule_id": "batched-local-three-factor-option-A",
            "live_refinement_mode": result.report["live_refinement_mode"],
            "report": {**result.report, "fit_seconds": selected["fit_seconds"],
                       "before": base_scores, "after": selected["scores"],
                       "selected_method": method, "method_comparison": comparison,
                       "selection_uses_heldout": False,
                       "status": "CANDIDATE_ONLY_LIVE_GATE_NOT_RUN"}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    capture = sub.add_parser("capture")
    fit = sub.add_parser("fit")
    for cmd in (capture, fit):
        cmd.add_argument("--bundle", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    capture.add_argument("--seed", type=int, required=True)
    fit.add_argument("--capture", type=Path, required=True)
    fit.add_argument("--epochs", type=int, default=4)
    fit.add_argument("--batch-size", type=int, default=16)
    fit.add_argument("--lr", type=float, default=.1)
    fit.add_argument("--anchor", type=float, default=0.)
    fit.add_argument("--method", choices=METHODS, default="sgd")
    fit.add_argument("--compare-methods", nargs="*", choices=METHODS, default=())
    fit.add_argument("--ridge", type=float, default=.1)
    fit.add_argument("--margin", type=float, default=1.)
    fit.add_argument("--distill", type=float, default=.1)
    fit.add_argument("--temperature", type=float, default=2.)
    fit.add_argument("--expected-seed", type=int)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Refusing to overwrite an existing output")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    artifact = (capture_bundle(args.bundle, seed=args.seed, device=device) if args.command == "capture"
                else fit_candidate(args.bundle, args.capture, device=device, epochs=args.epochs,
                                   batch_size=args.batch_size, lr=args.lr, anchor=args.anchor, method=args.method,
                                   compare_methods=args.compare_methods, ridge=args.ridge, margin=args.margin,
                                   distill=args.distill, temperature=args.temperature, expected_seed=args.expected_seed))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        torch.save(artifact, stream)
    print(json.dumps({"format": artifact["format"], "out": str(args.out), "sha256": sha_file(args.out),
                      "report": artifact.get("report", {"rows": len(artifact.get("examples", ())),
                               "capture_seconds": artifact.get("capture_seconds")})}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
