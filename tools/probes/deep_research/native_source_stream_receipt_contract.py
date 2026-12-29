"""V663 detached source-identity/complete-prompt contract for V662.

Receipt validation is NOT native authentication. An actual streaming capture
must independently pin the candidate's owner, W, score geometry and sources
around every prompt. The helper deliberately never labels an invalid prefix as
a scientific reject/admit result.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from tools.probes.deep_research.native_reject_only_source_stream import SourceRejectStream

_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class SourcePrompt:
    key: str
    family: str
    source_record_sha256: str
    query_mode: str
    expected_ids: tuple[int, ...]


def qualified_prompt(receipt):
    """Return declared source identity and ordered eventful keys.

    Every expected target position must be present, including eventless ones.
    Position/target mismatch or non-training receipt is invalid; it is not an
    observed eventless position. No score threshold is applied here.
    """
    required={"split","key","family","source_record_sha256","query_mode","expected_ids","positions"}
    if not isinstance(receipt,dict) or not required<=receipt.keys():
        raise ValueError("incomplete source prompt receipt metadata")
    if receipt["split"] != "train":
        raise ValueError("non-training source receipt")
    key, family, source, mode = (receipt[k] for k in ("key", "family", "source_record_sha256", "query_mode"))
    if not all(type(v) is str and v for v in (key, family, source, mode)) or _SHA256.fullmatch(source) is None:
        raise ValueError("invalid source prompt identity")
    if not isinstance(receipt["expected_ids"],(tuple,list)) or not isinstance(receipt["positions"],(tuple,list)):
        raise ValueError("invalid source position/target inventory")
    ids = tuple(receipt["expected_ids"])
    if not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("invalid expected source token inventory")
    positions = receipt["positions"]
    if len(positions) != len(ids):
        raise ValueError("incomplete source position inventory")
    rows = []
    for i, (target, pos) in enumerate(zip(ids, positions, strict=True)):
        if not isinstance(pos,dict) or not {"position","target","eventful"}<=pos.keys():
            raise ValueError("incomplete source position receipt")
        if type(pos["position"]) is not int or pos["position"] != i or type(pos["target"]) is not int or pos["target"] != target:
            raise ValueError("source position/target drift")
        if type(pos["eventful"]) is not bool:
            raise ValueError("invalid source event qualification")
        if pos["eventful"]:
            rows.append((key, i, target))
    return SourcePrompt(key, family, source, mode, ids), tuple(rows)


class ReceiptQualifiedSourceStream:
    """Bind V662 categorical score stream to complete source receipts."""
    def __init__(self, pre_receipts, pre_keys, pre_content, pre_role, *, eos_token):
        items = tuple(qualified_prompt(r) for r in pre_receipts)
        self.prompts = tuple(p for p, _ in items)
        keys = tuple(k for _, rows in items for k in rows)
        if tuple(pre_keys) != keys:
            raise ValueError("pre gaps not aligned to eventful source positions")
        self._gate = SourceRejectStream(tuple(p.key for p in self.prompts), keys, pre_content, pre_role, eos_token=eos_token)

    def observe(self, receipt, post_keys, post_content, post_role):
        s = self._gate.status()
        if s["status"] != "pending":
            raise RuntimeError("gate already resolved")
        prompt, keys = qualified_prompt(receipt)
        if prompt != self.prompts[s["observed_prompts"]]:
            raise ValueError("source prompt identity/order drift")
        if tuple(post_keys) != keys:
            raise ValueError("post gaps not aligned to eventful source positions")
        return self._gate.observe_whole_prompt(prompt.key, keys, post_content, post_role)

    def status(self):
        return self._gate.status()
