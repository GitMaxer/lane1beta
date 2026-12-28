"""Independent exact native sensory-owner admission after checkpoint restore.

A receipt attests existing learned owner and source, not a way to import
anchors or reconstruct missing content. Reads remain explicitly opt-in.
"""
from __future__ import annotations

_FORMAT="cam.sensory-owner-manifest.v1"


def sensory_owner_manifest(owner,*,source_sha256,disposable=False):
    from .cam_sensory_anchor import _eligible,_unstacked
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.memory.hippocampus import Hippocampus
    if (type(owner) is not Hippocampus or disposable is not True or not _unstacked()
        or source_sha256!=runtime_source_sha256() or owner.w_ca3.numel()>4_000_000):
        raise ValueError("Exact idle disposable native sensory owner/source required")
    active,rejected=_eligible(owner)
    if rejected or len(active)!=len(owner.cam_sensory_anchors) or len(active)!=len(owner.episodes):
        raise ValueError("Incomplete, ambiguous or stale native sensory anchor owner")
    rows=[dict(eid=eid,row_index=active[eid][0],receipt_sha256=active[eid][2],
               row_sha256=active[eid][1]["row_sha256"],address_id=active[eid][1]["address_id"],
               input_sha256=active[eid][1]["input_sha256"]) for eid in sorted(active)]
    learned=dict(weights=(owner.w_ca3,owner.w_ca3_assoc,owner.w_ca3_seq),episodes=owner.episodes,
                 anchors=owner.cam_sensory_anchors,dht_episodes=owner.vsa_dht.episodes_vsa,
                 dht_codes=owner.vsa_dht.episode_slot_codes,actual_writes=owner.n_stored,
                 width=owner.cfg.n_ec)
    return dict(format=_FORMAT,source_sha256=source_sha256,owner_sha256=data_sha256(learned),rows=rows,
                ledger_sha256=data_sha256(owner.cam_sensory_anchors),records=len(rows),
                width=owner.cfg.n_ec,actual_writes=owner.n_stored)


def verify_sensory_owner_manifest(owner,manifest,*,expected_manifest_sha256,disposable=False):
    from ziwago.organism.trainer_handoff import data_sha256
    if (type(manifest) is not dict or set(manifest)!={"format","source_sha256","owner_sha256","rows","ledger_sha256","records","width","actual_writes"}
        or manifest["format"]!=_FORMAT or type(expected_manifest_sha256) is not str or len(expected_manifest_sha256)!=64
        or data_sha256(manifest)!=expected_manifest_sha256):
        raise ValueError("Independent exact sensory manifest identity required")
    actual=sensory_owner_manifest(owner,source_sha256=manifest["source_sha256"],disposable=disposable)
    if actual!=manifest:raise ValueError("Restored native sensory owner differs from attested manifest")
    return dict(status="EXACT_NATIVE_SENSORY_OWNER",manifest_sha256=expected_manifest_sha256,
                records=actual["records"],owner_sha256=actual["owner_sha256"],source_sha256=actual["source_sha256"])
