#!/usr/bin/env python3
"""Independent seed-only wrapper around exact G11 v2 donor. No donor edits."""
import argparse,hashlib,json
from pathlib import Path
import run_g11 as g11
DONOR_SHA="29eed5c1659c0572453ef296c9c5a8461aaeef40d037b2e1b0729029f7247bde"
FRESH_SEED=4031
def req(v,m):
    if not v:raise RuntimeError(m)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=[FRESH_SEED],required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    req(hashlib.sha256(Path(g11.__file__).read_bytes()).hexdigest()==DONOR_SHA,"exact immutable G11 v2")
    req(g11.SEEDS==(4013,4019,4027) and a.seed not in g11.SEEDS,"independent fresh seed")
    g11.verify_pins()
    req(g11.rn.ar.available()>=5033165,"donor pre-owner MemAvailable floor")
    # Sole protocol adjustment: extend seed allowlist in this disposable process.
    # Donor run, stock parity, source/bank/native writer/observer, physical clock,
    # four treatments, source/panel/schedule, randomization and bounds unchanged.
    g11.SEEDS=(FRESH_SEED,)
    written=0
    with a.out.open("x")as f:
        def emit(r):
            nonlocal written
            line=json.dumps(r,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n"
            written+=len(line.encode());g11.req(written<=768*1024**2,"bounded log");f.write(line);f.flush()
        try:g11.run(a,emit)
        except BaseException as e:
            emit(dict(stage="terminal",status="FAIL",error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
