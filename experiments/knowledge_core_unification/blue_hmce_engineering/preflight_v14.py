#!/usr/bin/env python3
"""Source/runtime/asset contract only. This entry point NEVER constructs Flat."""
import argparse,json,subprocess
from pathlib import Path
from unified_kernel_v14 import Runtime,Kernel,Policy,HERE
from typed_geometry import require,sha
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);a=p.parse_args()
    k=Runtime(a.repo,a.assets)
    ref=json.loads((HERE/'V14_SHARED_SOURCE_RECEIPT.json').read_text())
    actual=subprocess.check_output(['git','-C',str(a.repo),'show',ref['commit']+':'+ref['file']])
    require(sha(actual)==ref['sha256'],'exact shared inspected lease source')
    blob=subprocess.check_output(['git','-C',str(a.repo),'rev-parse',ref['commit']+':'+ref['file']]).decode().strip()
    require(blob==ref['blob'],'exact historical shared lease blob')
    assert all(not x for x in (Kernel(Policy()).status()['native_source_filter_qualified'],Kernel(Policy()).status()['native_passive_writer_qualified'],Kernel(Policy()).status()['native_active_credit_qualified']))
    print('V14_SOURCE_ASSET_RUNTIME_SHARED_LEASE_PASS',len(k.pins),'native_owner_created',False)
