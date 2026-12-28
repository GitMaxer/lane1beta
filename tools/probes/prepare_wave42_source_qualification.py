"""Explicit detached Wave42 compatibility envelope for one reviewed source.

This utility does not import torch/native owners and is never imported by the
runtime. It materializes a separately qualified package only on explicit CLI
request. The original source-guard module stays unchanged and refuses the
new source; generated replacement still has its own exact byte and callable
guard. Unknown source/module bytes fail; no generic repin or caller hash input.
"""
from __future__ import annotations

import argparse
import hashlib
import struct
from pathlib import Path
import tempfile

RECORD_ID = "wave42-lean-bd42ed2"
QUALIFIED_SOURCE_COMMIT = "bd42ed2b18fc0cf12940ffff88415725c52dff33"
LEGACY_SOURCE_SHA256 = "a9cd763f37ffac5358b02b9500a2e0274910d9a7a5b98aa84eabd3a0dbad17b8"
QUALIFIED_SOURCE_SHA256 = "df07fc55d8ee81151680e114637df09c09c84961bd102480f178ee8915b216c3"
QUALIFIED_EVIDENCE_COMMIT = "ec13a9afb3e8176b14e0cf91276a4868eee08afb"
QUALIFIED_RECEIPT_MANIFEST_SHA256 = "699e2a05c3b2ba2654df7d0b487ceb3921b6bfe37725973b523a11311e870087"
QUALIFIED_PACKAGE = "zano_research_lean_bd42ed2"
QUALIFIED_RUNTIME_PACKAGE_SHA256 = "b6d9a5f1518655504e3ccf2ff1d5f495b549f2666d409f5414501c7f832dc023"
QUALIFIED_RUNTIME_FILE_COUNT = 232
# Exact module and output hashes independently tested in the evidence commit.
# No file patterns, dynamic wildcard, source-derived replacement hashes, or user
# supplied native content. Native code itself remains pinned by the generated
# full-file source guard at every actual replay call.
MODULES = (
    ('__init__.py', 'b10fe1288ac54fc3c50a58b57d34a471acec2b7eda724d217a790e0f8d7b85ea', 'b10fe1288ac54fc3c50a58b57d34a471acec2b7eda724d217a790e0f8d7b85ea'),
    ('held_mesh_replay.py', 'c74ec0bb21f233c7243cb079ef9c2d094024c2adf3745b5d8889803da7699aa8', 'c74ec0bb21f233c7243cb079ef9c2d094024c2adf3745b5d8889803da7699aa8'),
    ('native_factorized_dynamics.py', '90b2300ffbe679fa5d650728e5e7044954fb6baa8113653016e47076a5be3086', '505188337505d8d31b1dc18efee329f2b3764169a0ed4fd54886d1943c2eb321'),
    ('audit_factorized_dynamics.py', '10a28c0b49ca44bb352532fc660e1598b433acd51ef02babb981cde6c48552fe', '10a28c0b49ca44bb352532fc660e1598b433acd51ef02babb981cde6c48552fe'),
    ('audit_factorized_settlement.py', 'e765a1cb287482f0b700400cf96fc3417d0a6c82b3c400fea8da3a778f75003e', 'e765a1cb287482f0b700400cf96fc3417d0a6c82b3c400fea8da3a778f75003e'),
    ('recorded_projection.py', '12c85f66a7cdc4bc28d3e1152c632e82f611543c0833445d24d8d03fbb6515ec', '12c85f66a7cdc4bc28d3e1152c632e82f611543c0833445d24d8d03fbb6515ec'),
    ('compiled_recorded_projection.py', '1d0dedba991fe8ab72a2bd0bf23386ae6f7bdb00f5f85a9441cf68076f082564', '1d0dedba991fe8ab72a2bd0bf23386ae6f7bdb00f5f85a9441cf68076f082564'),
    ('compiled_recorded_projection.c', '710680ad57b26e64598635c2a02d7a9036f6e35d274d3b77fa22d6e9f78dccf1', '710680ad57b26e64598635c2a02d7a9036f6e35d274d3b77fa22d6e9f78dccf1'),
    ('audit_recorded_projection.py', '82d8a3e7dd148f880dcacdf04530203c18d2c532d553d79d084e5873a145b59a', '82d8a3e7dd148f880dcacdf04530203c18d2c532d553d79d084e5873a145b59a'),
    ('audit_compiled_recorded_projection.py', '065a32bdbb71e3cece205bd7352e81f1a1245c2fd29d4723472718b68cab72c0', '065a32bdbb71e3cece205bd7352e81f1a1245c2fd29d4723472718b68cab72c0'),
    ('delayed_credit.py', '56164d02e5b579e72a1205facde5d87afb07c1b98e4560748cde4086d8a50d33', '56164d02e5b579e72a1205facde5d87afb07c1b98e4560748cde4086d8a50d33'),
    ('matched_delayed_learning.py', '539a3fae725f256d423fb417123526cd5ad968f062b5f5fbd98cf9fd01ea5a79', '539a3fae725f256d423fb417123526cd5ad968f062b5f5fbd98cf9fd01ea5a79'),
    ('matched_metaplasticity.py', '495d03cffd620411aa3c8b832fa90a2b58cb578b7df4f1080c0eb1485ddfcd34', '495d03cffd620411aa3c8b832fa90a2b58cb578b7df4f1080c0eb1485ddfcd34'),
)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read_exact(path: Path, expected: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or nonregular qualified input: {path.name}")
    raw = path.read_bytes()
    if _sha(raw) != expected:
        raise ValueError(f"unreviewed qualified input bytes: {path.name}")
    return raw


def runtime_package_sha256(root: Path) -> tuple[str, int]:
    """Independent exact native package identity, without importing torch.

    This is trainer_handoff.runtime_source_sha256's typed hash for the
    string-to-string map of package source file hashes. It binds the broader
    actual consumer evidence when preparing the CI/research namespace. The
    generated per-call guard still uses its original full-file and callable
    checks, unchanged, rather than adding a full package file scan every tick.
    """
    native = Path(root) / "ziwago"
    values = {path.relative_to(native).as_posix(): _sha(path.read_bytes())
              for path in sorted(native.rglob("*.py"))}
    def frame(tag: bytes, raw: bytes) -> bytes:
        return tag + struct.pack(">Q", len(raw)) + raw
    def string(value: str) -> bytes:
        return frame(b"s", value.encode("utf-8"))
    digest = hashlib.sha256(b"ziwago.trainer-handoff.data.v1\0")
    digest.update(frame(b"d", struct.pack(">Q", len(values))))
    for key in sorted(values, key=lambda value: hashlib.sha256(string(value)).digest()):
        digest.update(string(key))
        digest.update(string(values[key]))
    return digest.hexdigest(), len(values)


def prepare(root: Path, record_id: str) -> Path:
    """Materialize the exact reviewed detached package, or refuse before writes.

    ``root`` is an explicit checkout location for test/setup use; no hash,
    package name, transform, or source assertion is supplied by the caller.
    Only the version above is approved by this checked-in reviewed record.
    """
    if record_id != RECORD_ID:
        raise ValueError("unknown Wave42 qualification record")
    root = Path(root).resolve()
    _read_exact(root / "ziwago/cortex/moe_cortex.py", QUALIFIED_SOURCE_SHA256)
    if runtime_package_sha256(root) != (QUALIFIED_RUNTIME_PACKAGE_SHA256, QUALIFIED_RUNTIME_FILE_COUNT):
        raise ValueError("unreviewed native runtime package/consumer bytes")
    parent = root / "tools/probes"
    original = parent / "zano_research"
    target = parent / QUALIFIED_PACKAGE
    if (original.is_symlink() or parent.is_symlink() or target.is_symlink()
            or parent.resolve() != parent or original.resolve() != original):
        raise ValueError("qualified source directories must not be symbolic links")
    outputs = {}
    for name, old_sha, new_sha in MODULES:
        raw = _read_exact(original / name, old_sha)
        if name == "native_factorized_dynamics.py":
            old = LEGACY_SOURCE_SHA256.encode("ascii")
            if raw.count(old) != 1:
                raise ValueError("unexpected legacy source qualification marker")
            raw = raw.replace(old, QUALIFIED_SOURCE_SHA256.encode("ascii"))
        if _sha(raw) != new_sha:
            raise ValueError(f"unreviewed qualified output bytes: {name}")
        outputs[name] = raw

    # Do not silently overwrite an existing conflicting research namespace.
    # Idempotent exact materialization is fine; a generated __pycache__ is
    # not a source file. Native runtime never reads this helper or its outputs.
    if target.exists():
        if not target.is_dir():
            raise ValueError("qualified namespace is not a directory")
        names = {path.name for path in target.iterdir() if path.name != "__pycache__"}
        if names != set(outputs):
            raise ValueError("qualified namespace has unexpected source inventory")
        for name, raw in outputs.items():
            _read_exact(target / name, _sha(raw))
        return target

    # Stage all reviewed bytes before exposing the new explicit namespace.
    with tempfile.TemporaryDirectory(prefix="wave42-qualified-", dir=parent) as tmp:
        staged = Path(tmp) / QUALIFIED_PACKAGE
        staged.mkdir()
        for name, raw in outputs.items():
            (staged / name).write_bytes(raw)
        if target.exists() or target.is_symlink():
            raise ValueError("qualified namespace changed during materialization")
        staged.rename(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", required=True, choices=(RECORD_ID,))
    args = parser.parse_args()
    checkout = Path(__file__).resolve().parents[2]
    path = prepare(checkout, args.record)
    print(f"Qualified detached namespace prepared: {path.name} ({QUALIFIED_SOURCE_SHA256})")


if __name__ == "__main__":
    main()
