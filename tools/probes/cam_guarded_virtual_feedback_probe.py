"""CXXIV factorial guard x virtual feedback on deferred native projector."""
import argparse,gzip,json
from pathlib import Path
from tools.probes.cam_position_projector_credit_probe import run
from ziwago.research.cam_pair_feedback import GUARDED_MODE
MODES=("projector_native","projector_deferred","projector_deferred_guard","projector_deferred_virtual_feedback",GUARDED_MODE)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,required=True)
    p.add_argument("--variant",choices=("standard","alternate_labels"),required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error("Require new output")
    row=run(a.seed,a.variant,modes=MODES)
    with gzip.open(a.out,"xt") as f:json.dump(dict(status="ACTUAL_NATIVE_GUARDED_VIRTUAL_FEEDBACK",fixtures=[row],G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
