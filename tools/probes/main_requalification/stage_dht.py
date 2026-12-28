"""Copy only research-only DHT tools into clean detached main pin."""
from pathlib import Path
import argparse,subprocess
from tools.probes.main_requalification.stage import ROOT,PIN,git

def stage(target):
    target=target.resolve()
    if target==ROOT or git(target,"rev-parse","HEAD")!=PIN or git(target,"status","--porcelain"):
        raise ValueError("clean detached exact main receiver required")
    if subprocess.run(["git","-C",str(target),"symbolic-ref","-q","HEAD"],capture_output=True).returncode==0:
        raise ValueError("not detached")
    package=target/"tools/probes/deep_research"
    def write(src,dst):
        if dst.exists():raise ValueError("refuse overwrite")
        dst.write_text(src.read_text().replace("from ziwago.research.","from tools.probes.deep_research."))
    for name in ("native_revision","packed_dht_scan","vector_dht_scan","dht_read_window"):
        write(ROOT/f"ziwago/research/{name}.py",package/f"{name}.py")
    for name in ("packed_dht_scan","vector_dht_scan","dht_read_window"):
        write(ROOT/f"tests/test_research_{name}.py",target/f"tests/test_main_dht_{name}.py")
    for name in ("dht_window_panel_v44","dht_window_panel_v45"):
        write(ROOT/f"tools/probes/main_requalification/{name}.py",package/f"{name}.py")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("target",type=Path);stage(p.parse_args().target)
