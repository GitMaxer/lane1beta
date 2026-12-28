"""Stage exact-main resource archive qualification in a separate detached clean worktree."""
from pathlib import Path
import argparse
from tools.probes.main_requalification.stage_subspace import stage,ROOT

def stage_more(target):
    stage(target);package=target/"tools/probes/deep_research"
    def write(src,dst):
        if dst.exists():raise ValueError("refuse overwrite")
        s=src.read_text().replace("from ziwago.research.","from tools.probes.deep_research.")
        dst.write_text(s)
    write(ROOT/"ziwago/research/resource_column_archive.py",package/"resource_column_archive.py")
    write(ROOT/"tests/test_research_resource_column_archive.py",target/"tests/test_main_resource_column_archive.py")
    write(ROOT/"tools/probes/main_requalification/resource_archive_main_panel_v140.py",package/"resource_archive_main_panel_v140.py")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("target",type=Path);stage_more(p.parse_args().target.resolve())
