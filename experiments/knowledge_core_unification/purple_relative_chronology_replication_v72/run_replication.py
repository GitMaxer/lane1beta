"""P72: prospective independent seed6101 of immutable P61 native protocol."""
from __future__ import annotations
import argparse,hashlib,importlib.util,sys
from pathlib import Path
MANIFEST_SHA='1fd45e0e6d7eef5f20e68e82050bf17589500aaa3a9e6e485c19ede91ba8492e'
RUN_SHA='3b02950f52644e355a0271168212b33fb8ff61be9e81cb2c35dabe22d8b10272'
SEED=6101
def sha(x):return hashlib.sha256(x).hexdigest()
def require(ok,why):
    if not ok:raise RuntimeError(why)
def main():
    p=argparse.ArgumentParser();p.add_argument('--p61',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--blue',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    root=a.p61.resolve();manifest=(root/'SHA256SUMS').read_bytes();require(sha(manifest)==MANIFEST_SHA,'exact finalized P61 manifest')
    for line in manifest.decode().splitlines():
        digest,path=line.split('  ',1);f=(root/path).resolve()
        require(f.is_relative_to(root)and f.is_file()and sha(f.read_bytes())==digest,'exact finalized P61 file')
    run=root/'run.py';require(sha(run.read_bytes())==RUN_SHA,'exact finalized P61 native runner')
    sys.path.insert(0,str(root))
    spec=importlib.util.spec_from_file_location('p61_exact_recipe',run);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    require(mod.donor.SEED==3669,'expected original fixed donor seed')
    # Only local independent owner RNG configuration changes; same protocol,
    # exact checked original runner, no modification of pinned runtime code.
    mod.donor.SEED=SEED
    sys.argv=[str(run),'--repo',str(a.repo),'--blue',str(a.blue),'--assets',str(a.assets),'--out',str(a.out)]
    mod.main()
if __name__=='__main__':main()
