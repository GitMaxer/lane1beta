"""Whole-Flat-organism external weight handoff, v2.

This is a delta bundle over one exact paused original, not a portable v1 slot
replacement. Nothing about the topology, state, tokenizer, masks or physical
runtime is retrained/recreated. External optimization sees detached native
owner arrays and constraints; source fingerprints prove the receiver is the
original, not that the proposal is useful. Stage only, then evaluate.
"""
from __future__ import annotations

from contextlib import contextmanager
import torch

from ziwago.organism.trainer_handoff import (
    HandoffError, data_sha256, runtime_source_sha256, _module,
    _runtime_digests, _quiescent, _tick, _weights_valid, _rule,
    SAME_RULE_ID, _owned_evidence, _SHA, _require_disjoint_owner_storage,
)
from ziwago.cognition.language.role_vsa import operator_sha256

EXPORT = "ziwago.flat-native-weight-export.v2"
FORMAT = "ziwago.flat-native-weight-bundle.v2"
MANIFEST = "ziwago.slot-package.v2"


def _inventory(core):
    addresses = [f"cortex/{i}" for i in range(core.moe_cortex.n_columns)] + ["mesh", "decoder_sll"]
    owners, paths, constraints, kinds = {}, {}, {}, {}
    for address in addresses:
        kind, weights, relpaths, limits = _module(core, address)
        owners[address], constraints[address], kinds[address] = weights, limits, kind
        for name, path in relpaths.items():
            paths[(address, name)] = path
    flat = {(address, name): value for address, weights in owners.items() for name, value in weights.items()}
    if len({id(v) for v in flat.values()}) != len(flat):
        raise HandoffError("Several trainable paths unexpectedly share the same owner")
    _require_disjoint_owner_storage(flat)
    return owners, paths, flat, constraints, kinds



def _admit_anchor_metadata(anchor):
    """The typed v2 anchor is provenance, not a numerically equal label."""
    if not isinstance(anchor, dict):
        raise HandoffError("Missing canonical native anchor metadata")
    if (type(anchor.get("seed")) is not int
            or type(anchor.get("physical_tick")) is not int or anchor["physical_tick"] < 0
            or type(anchor.get("runtime_version")) is not int
            or not isinstance(anchor.get("torch_version"), str) or not anchor["torch_version"]
            or any(not isinstance(anchor.get(k), str) or not _SHA.fullmatch(anchor[k])
                   for k in ("runtime_sha256", "non_weight_state_sha256", "runtime_source_sha256",
                             "tokenizer_sha256", "role_vsa_sha"))):
        raise HandoffError("Invalid native anchor identity: seed, tokenizer, runtime metadata or digest")
    topology, binding = anchor.get("topology"), anchor.get("binding_slice")
    if (not isinstance(topology, list) or len(topology) != 2 or
            any(type(n) is not int or n <= 0 for n in topology) or
            (binding is not None and (not isinstance(binding, list) or len(binding) != 2 or
             any(type(n) is not int for n in binding) or binding != [128, 384]))):
        raise HandoffError("Invalid native anchor topology/binding metadata")


def _anchor(core, paths, flat):
    full, other, version = _runtime_digests(core, paths, owners=flat)
    anchor = {
        "runtime_sha256": full, "non_weight_state_sha256": other,
        "runtime_version": version, "seed": core.seed,
        "runtime_source_sha256": runtime_source_sha256(),
        "torch_version": str(torch.__version__),
        "tokenizer_sha256": core.tokenizer_sha256,
        "physical_tick": _tick(core),
        "topology": [core.moe_cortex.n_columns, core.moe_cortex.neurons_per_column],
        "role_vsa_sha": operator_sha256(),
        "binding_slice": [128, 384] if core.spiking_language_loop.architecture_id == "mesh-coincidence-v1-64x2-history" and core.spiking_language_loop.d_features == 516 else None,
    }
    _admit_anchor_metadata(anchor)
    return anchor


def extend_native_vocabulary(core, token_ids, *, authorized=False):
    """Explicit native append-only registration BEFORE export, no tick/learning.

    Appends only caller-declared IDs from the original tokenizer and uses the
    original runtime's ensure_tokens initializer. Old columns are restored
    byte-for-byte because the native helper re-normalizes every column.
    Result becomes the new exact handoff anchor; never silently expands during
    package installation. Caller owns this authorized change to paused state.
    """
    if authorized is not True:
        raise HandoffError("Explicit authorization of native vocabulary extension required")
    _quiescent(core)
    loop = core.spiking_language_loop
    old_ids = list(loop.token_ids)
    old = set(old_ids)
    raw = core._id_to_token_raw
    if (not isinstance(token_ids,(tuple,list)) or
            any(type(t) is not int or t not in raw for t in token_ids) or
            len(set(token_ids)) != len(token_ids)):
        raise HandoffError("Vocabulary extension requires unique actual original tokenizer IDs")
    append = [t for t in token_ids if t not in old]
    clock = _tick(core)
    if not append:
        # Already registered vocabulary is a true physical no-op. Do not copy
        # the same projector over itself (bumps its version and invalidates
        # otherwise valid owner receipts) or create a rollback before-image.
        owner = loop.w_projector
        if (loop.token_to_col != {t:i for i,t in enumerate(old_ids)} or
                owner.ndim != 2 or owner.shape[1] != len(old_ids)):
            raise HandoffError("Native vocabulary mapping is inconsistent")
        version = int(owner._version)
        digest = data_sha256(owner)
        if (_tick(core) != clock or loop.w_projector is not owner or
                int(owner._version) != version or list(loop.token_ids) != old_ids or
                loop.token_to_col != {t:i for i,t in enumerate(old_ids)}):
            raise HandoffError("Original changed during no-op vocabulary receipt")
        return {"old_count":len(old_ids), "new_count":len(old_ids),
                "appended_token_ids":[], "physical_ticks":0,
                "preserved_old_columns_sha256":digest,
                "tokenizer_sha256":core.tokenizer_sha256}
    before = loop.w_projector.detach().clone()
    from ziwago.organism.flat import _checkpoint_restore_transaction
    with _checkpoint_restore_transaction(core):
        loop.ensure_tokens(append)
        if list(loop.token_ids) != old_ids + append or loop.token_to_col != {t:i for i,t in enumerate(old_ids+append)}:
            raise HandoffError("Native vocabulary append did not preserve original mapping")
        with torch.no_grad():
            loop.w_projector[:, :len(old_ids)].copy_(before)
        from ziwago.cortex.moe_cortex import _runtime_tensor_bytes_equal
        if _tick(core) != clock or not _runtime_tensor_bytes_equal(loop.w_projector[:, :len(old_ids)], before):
            raise HandoffError("Vocabulary append advanced time or changed old columns")
    return {"old_count":len(old_ids), "new_count":len(old_ids)+len(append),
            "appended_token_ids":append, "physical_ticks":0,
            "preserved_old_columns_sha256":data_sha256(before),
            "tokenizer_sha256":core.tokenizer_sha256}


def export_native_bundle(core):
    """External trainable arrays only: no arbitrary live runtime checkpoint.

    Caller must hold the original paused at a quiescent physical boundary.
    No clock, chemistry or event processing is performed.
    """
    _quiescent(core)
    owners, paths, flat, constraints, kinds = _inventory(core)
    anchor = _anchor(core, paths, flat)
    weights = {s: {k: v.detach().cpu().clone() for k,v in w.items()} for s,w in owners.items()}
    for address in owners:
        _weights_valid(weights[address], weights[address], constraints[address], require_projector_normalization=False)
    if _anchor(core, paths, flat) != anchor or data_sha256(owners) != data_sha256(weights):
        raise HandoffError("Original changed during external export")
    result = {"format": EXPORT, "original": anchor, "weights": weights, "constraints": constraints, "slot_types": kinds}
    result["export_sha256"] = data_sha256(result)
    return result


def _check_export(export):
    if (not isinstance(export, dict) or export.get("format") != EXPORT or
            export.get("export_sha256") != data_sha256({k:v for k,v in export.items() if k != "export_sha256"})):
        raise HandoffError("Invalid source export digest")
    _admit_anchor_metadata(export.get("original"))
    count = export["original"]["topology"][0]
    expected = {f"cortex/{i}" for i in range(count)} | {"mesh", "decoder_sll"}
    if any(not isinstance(export.get(k), dict) or set(export[k]) != expected
           for k in ("weights", "constraints", "slot_types")):
        raise HandoffError("Missing or unexpected native slot")
    for s,w in export["weights"].items():
        _weights_valid(w,w, export["constraints"][s], require_projector_normalization=False)


def make_native_bundle(export, proposed, *, learning_rule_id, live_refinement_mode,
                       norm_corridors=None):
    """Prepare a separate v2 package per address; unchanged owners stay exact.

    A corridor may be supplied by an actual trainer. It is not inferred
    from weight norms nor asserted to be calibrated without measurements.
    """
    _check_export(export)
    _rule(learning_rule_id, live_refinement_mode)
    if set(proposed) != set(export["weights"]):
        raise HandoffError("Every native zone, Mesh and decoder must be present")
    if norm_corridors is not None and (not isinstance(norm_corridors, dict) or set(norm_corridors) != set(proposed)):
        raise HandoffError("Corridor inventory differs from native slots")
    packages = {}
    for s, w in proposed.items():
        base = export["weights"][s]
        changed = data_sha256(w) != data_sha256(base)
        _weights_valid(base,w,export["constraints"][s],require_projector_normalization=changed)
        payload = {k:v.detach().cpu().clone() for k,v in w.items()}
        packages[s] = {"manifest": {
            "schema_version": MANIFEST, "slot_id": s, "slot_type": export["slot_types"][s],
            "payload_sha256": data_sha256(payload), "base_sha256": data_sha256(base),
            "source_export_sha256": export["export_sha256"],
            "organism_runtime_sha256": export["original"]["runtime_sha256"],
            "learning_rule_id": learning_rule_id, "live_learning_rule_id": SAME_RULE_ID,
            "live_refinement_mode": live_refinement_mode, "role_vsa_sha": export["original"]["role_vsa_sha"],
            "binding_slice": _owned_evidence(export["original"]["binding_slice"]),
            # Evidence is data-only at the point of packaging. Each package
            # owns its manifest independently of source and sibling inputs.
            "norm_corridors": None if norm_corridors is None else _owned_evidence(norm_corridors[s]),
            "status": "EXTERNAL_PROPOSAL_NOT_LIVE_VALIDATED",
        }, "payload": payload}
    result = {"format": FORMAT, "original": _owned_evidence(export["original"]), "packages": packages,
              "source_export_sha256": export["export_sha256"]}
    result["bundle_sha256"] = data_sha256(result)
    return result


def _validate(core, export, bundle):
    _check_export(export)
    _quiescent(core)
    owners, paths, flat, constraints, kinds = _inventory(core)
    if (data_sha256(_anchor(core,paths,flat)) != data_sha256(export["original"]) or
            data_sha256(owners) != data_sha256(export["weights"]) or
            data_sha256(constraints) != data_sha256(export["constraints"]) or kinds != export["slot_types"]):
        raise HandoffError("Receiver is not the exact paused original")
    if (not isinstance(bundle,dict) or bundle.get("format") != FORMAT or
            bundle.get("bundle_sha256") != data_sha256({k:v for k,v in bundle.items() if k!="bundle_sha256"}) or
            data_sha256(bundle.get("original")) != data_sha256(export["original"]) or bundle.get("source_export_sha256") != export["export_sha256"] or
            set(bundle.get("packages",{})) != set(owners)):
        raise HandoffError("Invalid bundle digest/anchor/inventory")
    # Regenerate canonical manifests so even a rehashed inconsistent package is rejected.
    packages = bundle["packages"]
    first = next(iter(packages.values()))["manifest"]
    rule, mode = first["learning_rule_id"], first["live_refinement_mode"]
    proposals = {s:p["payload"] for s,p in packages.items()}
    corridors = {s:p["manifest"]["norm_corridors"] for s,p in packages.items()}
    canonical = make_native_bundle(export,proposals,learning_rule_id=rule,live_refinement_mode=mode,norm_corridors=corridors)
    if canonical["bundle_sha256"] != bundle["bundle_sha256"]:
        raise HandoffError("Bundle has inconsistent per-slot manifests or payload")
    return owners, paths


class _RollbackStage(Exception):
    pass


@contextmanager
def stage_native_bundle(core, export, bundle, *, disposable=False):
    """Atomically stage across all native owners and always restore full state.

    Production disk-backed checkpoint transaction provides rollback even for
    dynamic changes during a probe. No changed-state commit API. Caller must
    exclusively pause a disposable receiver; evaluate actual physiology under
    its native evaluation_context, never trainer-provided synthetic receipts.
    """
    if disposable is not True:
        raise HandoffError("Explicit disposable exact-state stage required")
    owners, paths = _validate(core,export,bundle)
    from ziwago.organism.flat import _checkpoint_restore_transaction
    try:
        with _checkpoint_restore_transaction(core):
            with torch.no_grad():
                for address, weights in owners.items():
                    package = bundle["packages"][address]
                    manifest = package["manifest"]
                    # _validate has independently checked the exact original
                    # owners and regenerated canonical per-slot payload hashes.
                    # Avoid a redundant write/version change for unchanged slots;
                    # the independent post-install and final rollback checks stay.
                    if manifest["payload_sha256"] == manifest["base_sha256"]:
                        continue
                    for name, owner in weights.items():
                        owner.copy_(package["payload"][name])
            _, _, flat, _, _ = _inventory(core)
            full, other, _ = _runtime_digests(core,paths,owners=flat)
            if other != export["original"]["non_weight_state_sha256"]:
                raise HandoffError("Installation changed coordinates or non-weight runtime state")
            observed = {s:{n: flat[(s,n)] for n in w} for s,w in owners.items()}
            for s,w in observed.items():
                if data_sha256(w) != bundle["packages"][s]["manifest"]["payload_sha256"]:
                    raise HandoffError("Installed payload bytes mismatch")
            yield {"status": "STAGED_ONLY", "runtime_sha256": full, "non_weight_state_sha256": other,
                   "physical_tick": _tick(core), "slots": list(owners),
                   "assimilation_claimed": False, "online_learning_tested": False}
            raise _RollbackStage()
    except _RollbackStage:
        pass
    finally:
        _validate(core,export,bundle)


def make_native_ablation(core, export, candidate, selected_slots):
    """Strictly repackage a subset of a joint candidate for attribution.

    All unselected native weights are the byte-identical exported original.
    Validate the full candidate first, and do not weaken source checks. An
    ablation is not independently trained and does not imply assimilation.
    """
    _validate(core, export, candidate)
    if not isinstance(selected_slots, (list, tuple, set, frozenset)):
        raise HandoffError("Explicit selected native slot inventory required")
    selected = set(selected_slots)
    if len(selected) != len(selected_slots) or not selected <= set(export["weights"]):
        raise HandoffError("Unknown or duplicated ablation slot")
    packages = candidate["packages"]
    first = next(iter(packages.values()))["manifest"]
    proposed = {slot: packages[slot]["payload"] if slot in selected else w
                for slot,w in export["weights"].items()}
    corridors = {slot: packages[slot]["manifest"]["norm_corridors"] if slot in selected else None
                 for slot in proposed}
    return make_native_bundle(export, proposed,
        learning_rule_id=first["learning_rule_id"],
        live_refinement_mode=first["live_refinement_mode"], norm_corridors=corridors)


def run_native_ablation(core, export, candidate, probe, *, disposable=False):
    """Matched no-op, decoder-only, Cortex+Mesh-only and full native probes.

    The caller owns a fixed independent evaluation plan and must use the same
    cases/decoding in each call. Every arm starts at the same paused receiver
    and global RNG state; all are rolled back, including on failure. Probe
    scores are returned verbatim, not promoted to an acceptance verdict.
    """
    if disposable is not True:
        raise HandoffError("Explicit disposable exact-state stage required")
    import json
    import random
    import numpy as np
    _validate(core, export, candidate)
    # The full source/candidate are caller-owned dictionaries. Each arm
    # already validates its current content, but validating a different
    # individually valid bundle between arms does not establish a matched
    # attribution experiment. Pin admission before invoking any callback.
    source_sha=export["export_sha256"]
    candidate_sha=candidate["bundle_sha256"]
    def require_admitted_identity(*, content=False):
        if (export.get("export_sha256")!=source_sha
                or candidate.get("bundle_sha256")!=candidate_sha):
            raise HandoffError("Source or candidate identity changed during native attribution")
        if content and (
                data_sha256({k:v for k,v in export.items() if k!="export_sha256"})!=source_sha
                or data_sha256({k:v for k,v in candidate.items() if k!="bundle_sha256"})!=candidate_sha):
            raise HandoffError("Source or candidate content changed during native attribution")
    all_slots=list(export["weights"])
    arms={"no_op":[], "decoder_only":["decoder_sll"],
          "cortex_mesh_only":[s for s in all_slots if s!="decoder_sll"],
          "full":all_slots}
    rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),
         torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)
    def restore_rng():
        random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
        if rng[3] is not None:
            torch.cuda.set_rng_state_all(rng[3])
    rows={}
    try:
        for name,slots in arms.items():
            restore_rng()
            require_admitted_identity()
            # This existing validation recomputes full content digests before
            # each new arm; checking the pinned header also rejects a rehashed
            # but different valid candidate.
            bundle=make_native_ablation(core,export,candidate,slots)
            with stage_native_bundle(core,export,bundle,disposable=True) as staged:
                try:
                    rows[name]={"selected_slots":slots,"probe":json.loads(json.dumps(probe(core),allow_nan=False)),
                                "staged_runtime_sha256":staged["runtime_sha256"]}
                finally:
                    restore_rng()
            # Stage rollback is complete before rejecting external changes.
            require_admitted_identity()
        # The final callback has no subsequent full-candidate validation.
        # Check content too, even if the caller retained the original labels.
        require_admitted_identity(content=True)
    finally:
        restore_rng()
    return {"status":"ATTRIBUTION_ONLY_NOT_ACCEPTED","arms":rows,
            "original_restored":True,"assimilation_claimed":False,"x":None}
