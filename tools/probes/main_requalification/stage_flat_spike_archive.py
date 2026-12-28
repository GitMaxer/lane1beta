"""Stage exact-main Flat event raster replay without touching tracked main files."""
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
    put("ziwago/research/spike_block_archive.py",pkg/"spike_block_archive.py")
    put("tests/test_research_spike_block_archive.py",target/"tests/test_main_spike_block_archive.py",(("ziwago.research.spike_block_archive","tools.probes.deep_research.spike_block_archive"),))
    put("tools/probes/deep_research_v_flat_spike_archive.py",pkg/"flat_spike_archive_main_panel_v191.py",(
        ("parents[2]","parents[3]"),("tools.probes.deep_research_v_public_bpe","tools.probes.deep_research.public_bpe_helpers"),
        ("tools.probes.deep_research_v_full_resource_homeostasis_stress","tools.probes.deep_research.resource_homeostasis_main_panel_v171"),
        ("ziwago.research.native_continual","tools.probes.deep_research.native_continual"),
        ("ziwago.research.spike_block_archive","tools.probes.deep_research.spike_block_archive")))
if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("target",type=Path);stage(q.parse_args().target.resolve())
