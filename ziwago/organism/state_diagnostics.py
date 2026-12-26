"""Offline comparison of quiescent data-only runtime snapshots.

Uses the existing handoff digest semantics, not a new acceptance gate.
Snapshots must remain immutable throughout comparison.
"""
from __future__ import annotations

import torch

from ziwago.organism.trainer_handoff import data_sha256


def compare_runtime_snapshots(before, after, *, max_differences=64):
    """Return bounded mismatch paths, preserving typed digest semantics.

    Tensor contents are compared bitwise by the canonical digest. Device
    placement and alias topology are outside that digest's contract.
    The limit bounds reported differences, not total traversal or hashing.
    """
    if type(max_differences) is not int or max_differences < 1:
        raise ValueError("max_differences must be a positive integer")
    before_sha = data_sha256(before)
    after_sha = data_sha256(after)
    differences = []
    truncated = False

    def record(path, kind):
        nonlocal truncated
        if len(differences) == max_differences:
            truncated = True
        else:
            differences.append({"path": path, "kind": kind})

    def walk(a, b, path):
        if truncated:
            return
        if isinstance(a, dict) and isinstance(b, dict):
            # Python equality conflates keys such as True and 1. Canonical
            # typed digests distinguish them, just as the handoff does.
            left = {data_sha256(k): k for k in a}
            right = {data_sha256(k): k for k in b}
            for digest in sorted(left.keys() | right.keys()):
                if truncated:
                    break
                if digest not in right:
                    record(path + (left[digest],), "removed")
                elif digest not in left:
                    record(path + (right[digest],), "added")
                else:
                    key = left[digest]
                    walk(a[key], b[right[digest]], path + (key,))
        elif (isinstance(a, (tuple, list)) and isinstance(b, (tuple, list))
              and isinstance(a, tuple) == isinstance(b, tuple)):
            for i in range(max(len(a), len(b))):
                if truncated:
                    break
                if i >= len(a):
                    record(path + (i,), "added")
                elif i >= len(b):
                    record(path + (i,), "removed")
                else:
                    walk(a[i], b[i], path + (i,))
        elif isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            if a.shape != b.shape:
                record(path, "tensor_shape")
            elif a.dtype != b.dtype:
                record(path, "tensor_dtype")
            elif data_sha256(a) != data_sha256(b):
                record(path, "tensor_bytes")
        elif data_sha256(a) != data_sha256(b):
            record(path, "value_or_type")

    if before_sha != after_sha:
        walk(before, after, ())
    return {
        "before_sha256": before_sha,
        "after_sha256": after_sha,
        "equal_under_handoff_digest": before_sha == after_sha,
        "differences": differences,
        "truncated": truncated,
        "diagnosis_only": True,
        "release_permitted": False,
    }
