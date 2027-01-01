"""Reproduce detached admission receipts on the exact common source."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
from .stage import materialize,CURRENT_COMMON,EXPECTED,PATCHES
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256

def verify(source,patch_root,wrong_source):
    checks={}
    with tempfile.TemporaryDirectory() as raw:
        t=Path(raw);corrupt=t/'corrupt';corrupt.mkdir()
        for rel,_ in PATCHES:
            p=corrupt/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(patch_root/rel,p)
        f=corrupt/PATCHES[0][0];f.write_bytes(f.read_bytes()+b'\n')
        try:materialize(source,corrupt,t/'badpatch')
        except ValueError:checks['wrong_patch_refused_before_destination']=not (t/'badpatch').exists()
        else:checks['wrong_patch_refused_before_destination']=False
        try:materialize(wrong_source,patch_root,t/'badsource')
        except ValueError:checks['wrong_source_refused_before_destination']=not (t/'badsource').exists()
        else:checks['wrong_source_refused_before_destination']=False
        (t/'occupied').mkdir()
        try:materialize(source,patch_root,t/'occupied')
        except ValueError:checks['existing_destination_refused']=True
        else:checks['existing_destination_refused']=False
        checks['exact_detached_result']=materialize(source,patch_root,t/'good')==EXPECTED
        checks['stock_source_unchanged']=runtime_package_sha256(source)==CURRENT_COMMON
    if not all(checks.values()):raise AssertionError(checks)
    return checks

def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('patch_root',type=Path);p.add_argument('wrong_source',type=Path);a=p.parse_args();print(json.dumps(verify(a.source,a.patch_root,a.wrong_source),sort_keys=True,indent=2))
if __name__=='__main__':main()
