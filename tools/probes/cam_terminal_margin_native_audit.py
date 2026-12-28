"""Independent terminal-margin archive verification and native metrics."""
import argparse,gzip,hashlib,json
from pathlib import Path
from tools.probes.cam_epistemic_transfer_audit import audit

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_TERMINAL_MARGIN_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],r["mode"],r["certificate"],r["held_post"],r["recovery"])
if __name__=="__main__":main()
