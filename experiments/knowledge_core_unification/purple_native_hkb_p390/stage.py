"""Materialize an exact HMT12 detached scientific local-readout candidate.
No runtime write in the original root. No default activation or semantic claim.
"""
import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from .birth import CURRENT_COMMON
EXPECTED=('126ef57af899164b56f6e43fe1e45c867bfe0d66acbfc5074b1f21cb91265327',255)
PATCHES=(
 ('purple_vsa2_cell_offset_physical_p293/local_offset.patch','d3881137c64780ca54870aa6197c57ebff3b98d3dad57bd83d4d1c622dbad4b7'),
 ('purple_vsa2_owner_bound_native_learning_p338/owner_bound_native_learning.patch','37ff404c7d7ad9161261ebd31043f2179db5f262b9914b3a389fd22490b8ab52'),
 ('purple_vsa2_native_staged_credit_p361/settle.patch','039d08d325acd38d1fff9027756674d2335897d514bde9591b42315e1aa1fd66'),
)

def materialize(source, patch_root, dest):
    source=source.resolve();patch_root=patch_root.resolve();dest=dest.resolve()
    if runtime_package_sha256(source)!=CURRENT_COMMON:
        raise ValueError('exact reviewed common source required')
    if dest.exists() or dest==source or source in dest.parents:
        raise ValueError('fresh detached destination outside source required')
    paths=[]
    for rel, expected in PATCHES:
        p=patch_root/rel
        if p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
            raise ValueError('exact reviewed patch required: '+rel)
        paths.append(p)
    dest.mkdir(parents=True)
    try:
        shutil.copytree(source/'ziwago',dest/'ziwago',ignore=shutil.ignore_patterns('__pycache__'))
        for p in paths:
            subprocess.run(['git','apply','--check',str(p)],cwd=dest,check=True)
            subprocess.run(['git','apply',str(p)],cwd=dest,check=True)
        if runtime_package_sha256(dest)!=EXPECTED:
            raise ValueError('detached output source hash mismatch')
        if runtime_package_sha256(source)!=CURRENT_COMMON:
            raise AssertionError('stock source changed')
    except BaseException:
        shutil.rmtree(dest)
        raise
    return EXPECTED

def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('patch_root',type=Path);p.add_argument('dest',type=Path);a=p.parse_args();print(materialize(a.source,a.patch_root,a.dest))
if __name__=='__main__':main()
