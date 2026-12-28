"""Stage exact-main resource-clock observer on a clean detached main receiver."""
from pathlib import Path
import argparse
from tools.probes.main_requalification.stage_resource_archive import stage_more,ROOT
def stage_packed(target):
    stage_more(target);package=target/"tools/probes/deep_research"
    def write(src,dst):
        if dst.exists():raise ValueError("refuse overwrite")
        dst.write_text(src.read_text().replace("from ziwago.research.","from tools.probes.deep_research."))
    write(ROOT/"ziwago/research/packed_resource_state.py",package/"packed_resource_state.py")
    write(ROOT/"tests/test_research_packed_resource_state.py",target/"tests/test_main_packed_resource_state.py")
    write(ROOT/"tools/probes/main_requalification/packed_resource_main_panel_v148.py",package/"packed_resource_main_panel_v148.py")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("target",type=Path);stage_packed(p.parse_args().target.resolve())
