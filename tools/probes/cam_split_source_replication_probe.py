"""Fresh untouched organism replication of simplex versus fixed split+source."""
import argparse,json
from pathlib import Path
from tools.probes.cam_orthogonal_epistemic_probe import run,REPLICATION_MODES

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[1373,1381,1399]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Require new output and bounded seeds")
    rows=[run(s,REPLICATION_MODES) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_SPLIT_SOURCE_REPLICATION",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
