#!/usr/bin/env python3
"""Stage detached V21 admission plus V19 actual SWR writer on main pin.

Run from research branch against a fresh detached worktree. No main
runtime file or tracked test is edited. This is not a merge.
"""
import argparse
from pathlib import Path
from tools.probes.main_requalification.stage import ROOT,stage


def stage_sleep(target):
    stage(target)
    target=target.resolve()
    def write(src,dst):
        if dst.exists():raise ValueError(f"refuse overwrite: {dst}")
        dst.write_text(src.read_text().replace("from ziwago.research.","from tools.probes.deep_research."))
    package=target/"tools/probes/deep_research"
    write(ROOT/"ziwago/research/versioned_sleep.py",package/"versioned_sleep.py")
    write(ROOT/"tools/probes/main_requalification/sleep_panel_v31.py",package/"sleep_panel_v31.py")
    write(ROOT/"tests/test_research_versioned_sleep.py",target/"tests/test_main_requalification_versioned_sleep.py")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("target",type=Path);stage_sleep(p.parse_args().target)
