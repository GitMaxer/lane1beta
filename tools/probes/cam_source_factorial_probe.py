"""Actual native 2x2 source residual by epistemic carrier ablation.

Fix strengths before observations: tangent or split, with or without the same
positive source residual. The actual held cases do not choose a policy.
"""
import argparse,json
from pathlib import Path
from tools.probes.cam_orthogonal_epistemic_probe import run,FACTORIAL_MODES

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=[1283,1381,1433,1447,1451])
    p.add_argument("--fixture-variant",choices=("standard","alternate_labels"),default="standard")
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Require new output and bounded seeds")
    rows=[run(s,FACTORIAL_MODES,fixture_variant=a.fixture_variant) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_SOURCE_CARRIER_FACTORIAL",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
