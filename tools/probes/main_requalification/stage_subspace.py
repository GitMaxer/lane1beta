"""Stage exact main research-only subspace modules and independently acquired panel."""
from pathlib import Path
import argparse,subprocess
from tools.probes.main_requalification.stage import ROOT,PIN,git

def stage(target):
    target=target.resolve()
    if target==ROOT or git(target,"rev-parse","HEAD")!=PIN or git(target,"status","--porcelain"):raise ValueError("clean exact detached main required")
    if subprocess.run(["git","-C",str(target),"symbolic-ref","-q","HEAD"],capture_output=True).returncode==0:raise ValueError("not detached")
    package=target/"tools/probes/deep_research"
    def write(src,dst,helper=False):
        if dst.exists():raise ValueError("refuse overwrite")
        s=src.read_text().replace("from ziwago.research.","from tools.probes.deep_research.")
        if helper:s=s.replace("parents[2]","parents[3]")
        dst.write_text(s)
    for name in ("subspace_projector","subspace_revision"):
        write(ROOT/f"ziwago/research/{name}.py",package/f"{name}.py")
        write(ROOT/f"tests/test_research_{name}.py",target/f"tests/test_main_{name}.py")
    write(ROOT/"tools/probes/deep_research_v_public_bpe.py",package/"public_bpe_helpers.py",True)
    write(ROOT/"tools/probes/main_requalification/subspace_main_panel_v68.py",package/"subspace_main_panel_v68.py")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("target",type=Path);stage(p.parse_args().target)
