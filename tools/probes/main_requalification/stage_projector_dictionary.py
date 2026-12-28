"""Stage exact main research-only portable/sparse projector archive tests."""
from pathlib import Path
import argparse
from tools.probes.main_requalification.stage_subspace import stage,ROOT

def stage_more(target):
    stage(target);package=target/"tools/probes/deep_research"
    def write(src,dst):
        if dst.exists():raise ValueError("refuse overwrite")
        s=src.read_text().replace("from ziwago.research.","from tools.probes.deep_research.").replace("from test_research_subspace_revision import","from test_main_subspace_revision import")
        dst.write_text(s)
    for n in ("projector_column_archive","projector_sparse_index_archive","projector_column_compute"):
        write(ROOT/f"ziwago/research/{n}.py",package/f"{n}.py")
        write(ROOT/f"tests/test_research_{n}.py",target/f"tests/test_main_{n}.py")
    write(ROOT/"tools/probes/main_requalification/dictionary_main_panel_v104.py",package/"dictionary_main_panel_v104.py")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("target",type=Path);stage_more(p.parse_args().target.resolve())
