"""Run in the detached next_role directory with pinned UKC01 PYTHONPATH."""
from pathlib import Path
import argparse, gzip, base64, json, hashlib
BASE=Path(__file__).resolve().parent
for filename in ("raw_bridge_v3.py","raw_harness_v2.py","raw_tests.py"):
    exec(compile((BASE/filename).read_text(encoding="utf-8"),str(BASE/filename),"exec"),globals())
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--raw",action="store_true",help="emit full raw gzip/base64 receipts")
    args=p.parse_args()
    for seed in (1123,1129,1151):
        z=fixture(seed);raw=canonical(z).encode("utf-8");repeat=raw==canonical(fixture(seed)).encode("utf-8")
        assert repeat
        print(json.dumps({"seed":seed,"counts":z["counts"],"focused":test_fixture(z),"raw_sha256":hashlib.sha256(raw).hexdigest(),"repeat":repeat},sort_keys=True))
        if args.raw:print(base64.b64encode(gzip.compress(raw,mtime=0)).decode("ascii"))
if __name__=="__main__":main()
