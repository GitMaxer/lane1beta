"""Stage exact-main compact effective-drive receiver without tracked edits."""
from pathlib import Path
import argparse
from tools.probes.main_requalification.stage_resource_homeostasis import stage_more,ROOT
def stage(target):
    stage_more(target);pkg=target/"tools/probes/deep_research"
    def put(src,dst,replacements=()):
        if dst.exists():raise ValueError("refuse overwrite")
        s=(ROOT/src).read_text()
        for a,b in replacements:s=s.replace(a,b)
        dst.write_text(s)
    for name in ("packed_resource_checkpoint","packed_resource_cache","packed_effective_buffer"):
        put(f"ziwago/research/{name}.py",pkg/(name+".py"))
    put("tests/test_research_packed_effective_buffer.py",target/"tests/test_main_packed_effective_buffer.py",(("ziwago.research.","tools.probes.deep_research."),))
    put("tools/probes/deep_research_v_flat_buffer_effective.py",pkg/"flat_buffer_effective_main_panel_v216.py",(
        ("parents[2]","parents[3]"),("tools.probes.deep_research_v_public_bpe","tools.probes.deep_research.public_bpe_helpers"),
        ("from ziwago.research.on_policy_rehearsal import capture_teacher_positions\n",""),
        ("ziwago.research.","tools.probes.deep_research.")))
if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("target",type=Path);stage(q.parse_args().target.resolve())
