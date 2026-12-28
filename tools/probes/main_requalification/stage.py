#!/usr/bin/env python3
"""Stage isolated V16/V17/V18/V20 modules on a clean, pinned main worktree.

Never modifies the research checkout or runtime source of target. Run
from research branch. Inspect/execute the staged tests on target only.
"""
import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
PIN = "5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f"
MODULES = ("native_revision", "temporal_order_bank", "delayed_credit", "successor_map")
PROBES = ("temporal_order", "delayed_credit", "successor_map")
TESTS = ("temporal_order_bank", "delayed_credit", "successor_map")


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def stage(target):
    target = target.resolve()
    if target == ROOT or git(target, "rev-parse", "HEAD") != PIN:
        raise ValueError("use a separate worktree at the exact main receiver pin")
    if git(target, "status", "--porcelain"):
        raise ValueError("target must begin clean")
    try:
        git(target, "symbolic-ref", "-q", "HEAD")
    except subprocess.CalledProcessError:
        pass
    else:
        raise ValueError("target must be detached, not main or any branch")
    package = target / "tools/probes/deep_research"
    if not package.is_dir():
        raise ValueError("main offline research port missing")
    def write(src, dst):
        if dst.exists():
            raise ValueError(f"refuse overwrite: {dst}")
        text = src.read_text().replace("from ziwago.research.", "from tools.probes.deep_research.")
        dst.write_text(text)
    for name in MODULES:
        write(ROOT / f"ziwago/research/{name}.py", package / f"{name}.py")
    for name in PROBES:
        path = f"tools/probes/deep_research_v_{name}.py"
        write(ROOT / path, target / path)
    for name in TESTS:
        path = f"tests/test_research_{name}.py"
        write(ROOT / path, target / path)
    for name in ("version_ancestry.py", "revision_panel.py"):
        write(ROOT / f"tools/probes/main_requalification/{name}", package / name)
    write(ROOT / "tools/probes/main_requalification/revision_ancestry_tests.py",
          target / "tests/test_main_requalification_revision_ancestry.py")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    stage(p.parse_args().target)
