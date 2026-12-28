"""Stage exact-main physical resource regulation shadow."""
from pathlib import Path
import argparse
from tools.probes.main_requalification.stage_packed_resource_clock import stage_packed,ROOT
def stage_more(target):
    stage_packed(target);p=target/"tools/probes/deep_research/resource_homeostasis_main_panel_v171.py"
    if p.exists():raise ValueError("refuse overwrite")
    p.write_text((ROOT/"tools/probes/main_requalification/resource_homeostasis_main_panel_v171.py").read_text())
if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("target",type=Path);stage_more(q.parse_args().target.resolve())
