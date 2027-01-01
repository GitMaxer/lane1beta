"""Read-only byte correspondence to exact Wave20's HMT-7 candidate manifest."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
PIN='fe696855aeeef4f206d4283f75601d5442dcc9f2ebcc37370450d034002f665f'
COMMIT='d07964765cabd72ce23a1c83b70010fa97568e06'
def digest(x):return hashlib.sha256(x).hexdigest()
def regular(root,name):
    p=Path(name)
    if p.is_absolute() or '..' in p.parts or not p.parts:raise ValueError('invalid review path')
    target=root/p
    if target.resolve()!=target or not target.is_file():raise ValueError('review file missing or redirected')
    return target.read_bytes()
def verify(root,raw):
    root=Path(root).resolve()
    if digest(raw)!=PIN:raise ValueError('wrong external review manifest')
    m=json.loads(raw)
    if m['current_commit']!=COMMIT:raise ValueError('wrong review candidate')
    out={}
    for grp,n in (('consumer_files',148),('mesh_files',31),('helpers',7)):
        v=m[grp]
        if len(v)!=n:raise ValueError('review inventory mismatch')
        for path,h in v.items():
            if digest(regular(root,path))!=h:raise ValueError('review source mismatch: '+path)
        out[grp]=dict(match=n,missing=[],changed=[])
    for path,v in m['changed_source'].items():
        if digest(regular(root/'ziwago',path))!=v['new']:raise ValueError('changed runtime mismatch: '+path)
    from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
    runtime,count=runtime_package_sha256(root)
    if runtime!=m['current_runtime'] or count!=245 or len(m['changed_source'])!=13:raise ValueError('runtime package mismatch')
    return dict(**out,current_runtime=runtime,files=count,exact_reviewed_candidate=True,historical_runtime=m['historical_runtime'],changed_source_match=13,changed_source_total=13,scope='byte correspondence to separate unapproved HMT7 review; no test rerun or pin change')
def main():
    p=argparse.ArgumentParser();p.add_argument('manifest',type=Path);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(verify(a.root,a.manifest.read_bytes()),sort_keys=True,indent=2)+'\n')
if __name__=='__main__':main()
