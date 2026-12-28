"""Stage exact-main B=1 native mesh plan requalification."""
from pathlib import Path
import argparse
from tools.probes.main_requalification.stage_flat_spike_archive import stage,ROOT
def stage_more(target):
    stage(target);pkg=target/"tools/probes/deep_research"
    def put(src,dst,replacements=()):
        if dst.exists():raise ValueError("refuse overwrite")
        s=(ROOT/src).read_text()
        for a,b in replacements:s=s.replace(a,b)
        dst.write_text(s)
    put("ziwago/research/mesh_batch1_projection_plan.py",pkg/"mesh_batch1_projection_plan.py")
    put("tests/test_research_mesh_batch1_projection_plan.py",target/"tests/test_main_mesh_batch1_projection_plan.py",(("ziwago.research.","tools.probes.deep_research."),))
    put("tools/probes/deep_research_v_flat_mesh_projection_plan.py",pkg/"flat_mesh_projection_main_panel_v260.py",(
        ("parents[2]","parents[3]"),("tools.probes.deep_research_v_public_bpe","tools.probes.deep_research.public_bpe_helpers"),
        ("tools.probes.deep_research_v_full_resource_homeostasis_stress","tools.probes.deep_research.resource_homeostasis_main_panel_v171"),
        ("ziwago.research.","tools.probes.deep_research.")))
if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("target",type=Path);stage_more(q.parse_args().target.resolve())
