"""Lightweight static audit of monolith sizes, D2H syncs, and legacy imports.

Uses pure Python AST/regex (zero torch import) so it runs in milliseconds with
negligible RAM. Emits deterministic JSON for tracking refactors and hot-path
device-to-host synchronizations across ``ziwago/``.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
from typing import Any

_SYNC_RE = re.compile(r"\.(item|tolist|cpu|numpy)\(")
_LEGACY_PREFIXES = ("ziwago.v1_spec", "ziwago.v2_spec", "ziwago.scco")


def _extract_imports(tree: ast.AST, current_pkg: str) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0:
                parts = current_pkg.split(".") if current_pkg else []
                keep = max(0, len(parts) - (node.level - 1))
                prefix = ".".join(parts[:keep])
                full = f"{prefix}.{mod}" if (prefix and mod) else (prefix or mod)
            else:
                full = mod
            if full:
                found.append(full)
    return found


def scan_repo(ziwago_root: Path, *, top_n: int = 15) -> dict[str, Any]:
    root = Path(ziwago_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Missing directory: {root}")

    file_rows: list[dict[str, Any]] = []
    legacy_edges: dict[str, list[dict[str, str]]] = {p: [] for p in _LEGACY_PREFIXES}
    total_syncs = 0
    total_lines = 0
    total_bytes = 0
    parse_errors: list[str] = []

    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        raw = path.read_bytes()
        text = raw.decode("utf-8", errors="replace")
        n_lines = len(text.splitlines())
        n_bytes = len(raw)
        n_syncs = len(_SYNC_RE.findall(text))
        total_syncs += n_syncs
        total_lines += n_lines
        total_bytes += n_bytes
        file_rows.append({
            "path": rel,
            "lines": n_lines,
            "bytes": n_bytes,
            "d2h_sync_calls": n_syncs,
        })

        mod_parts = list(path.relative_to(root).with_suffix("").parts)
        pkg_parts = mod_parts[:-1] if mod_parts and mod_parts[-1] != "__init__" else mod_parts[:-1]
        current_pkg = ".".join(["ziwago", *pkg_parts])
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError as exc:
            parse_errors.append(f"{rel}:{exc.lineno}: {exc.msg}")
            continue
        src_mod = ".".join(["ziwago", *mod_parts])
        for imp in sorted(set(_extract_imports(tree, current_pkg))):
            for prefix in _LEGACY_PREFIXES:
                if imp == prefix or imp.startswith(prefix + "."):
                    if not (src_mod == prefix or src_mod.startswith(prefix + ".")):
                        legacy_edges[prefix].append({"from": rel, "import": imp})

    by_lines = sorted(file_rows, key=lambda r: (-r["lines"], r["path"]))[:top_n]
    by_syncs = sorted(file_rows, key=lambda r: (-r["d2h_sync_calls"], r["path"]))[:top_n]
    return {
        "schema": "ziwago.monolith-sync-audit.v1",
        "file_count": len(file_rows),
        "total_lines": total_lines,
        "total_bytes": total_bytes,
        "total_d2h_sync_calls": total_syncs,
        "top_by_lines": by_lines,
        "top_by_d2h_syncs": by_syncs,
        "external_imports_of_legacy_or_scco": legacy_edges,
        "parse_errors": parse_errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static monolith & D2H sync audit for ziwago/")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2] / "ziwago")
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--with-partition-sha", action="store_true")
    args = parser.parse_args(argv)
    report = scan_repo(args.root, top_n=max(1, args.top))
    if args.with_partition_sha:
        from ziwago.organism.trainer_handoff import source_partition_manifest
        manifest = source_partition_manifest()
        report["source_partition"] = {
            "core_file_count": manifest["core_file_count"],
            "harness_file_count": manifest["harness_file_count"],
            "core_sha256": manifest["core_sha256"],
            "harness_sha256": manifest["harness_sha256"],
            "full_runtime_sha256": manifest["full_runtime_sha256"],
        }
    print(json.dumps(report, indent=2))
    return 0 if not report["parse_errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
