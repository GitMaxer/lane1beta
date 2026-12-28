"""Independent native audit under the preregistered two-mode replication."""
import argparse,gzip,hashlib,json
from pathlib import Path
from tools.probes.cam_orthogonal_epistemic_audit import audit as audit_geometry

def audit(raw):
    return audit_geometry(raw,modes=("epistemic_simplex","epistemic_split_source"))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_SPLIT_SOURCE_REPLICATION_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
if __name__=="__main__":main()
