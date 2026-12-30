#!/usr/bin/env python3
"""Extract exact completed-restored prefix of a failed/partial native JSONL.

No fabricated terminal, no deletion, no partial arm counted. Original raw
archive must be retained separately; incomplete rows remain disclosed.
"""
import argparse,hashlib,json
from pathlib import Path

def run(source,out):
    n=0;last=0;offset=0;last_stage=None;complete=[];invalid=0;raw=hashlib.sha256();terminal=None
    with source.open('rb')as f:
        for l in f:
            raw.update(l);offset+=len(l)
            if not l.endswith(b'\n'):invalid+=1;continue
            try:r=json.loads(l)
            except json.JSONDecodeError:invalid+=1;continue
            n+=1;last_stage=r.get('stage')
            if r['stage']=='arm_restored':last=offset;complete.append([r.get('order'),r.get('mode')])
            if r['stage']=='terminal':terminal=r
    assert last>0 and complete,'no completed restored native arm'
    sha=hashlib.sha256();left=last;lines=0
    with source.open('rb')as f,out.open('xb')as g:
        while left:
            b=f.read(min(1024**2,left));assert b;left-=len(b);sha.update(b);lines+=b.count(b'\n');g.write(b)
    return dict(scope='exact completed-restored prefix only, original untouched',source_name=source.name,raw_sha256=raw.hexdigest(),raw_bytes=offset,valid_rows=n,incomplete_or_invalid_rows=invalid,original_last_stage=last_stage,original_terminal=terminal,completed_arms=complete,prefix_sha256=sha.hexdigest(),prefix_bytes=last,prefix_lines=lines,unqualified_tail_bytes=offset-last,prefix_terminal_status=None)

def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--prefix',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);a=p.parse_args();d=run(a.source,a.prefix);a.manifest.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n');print({k:v for k,v in d.items()if k not in('original_terminal',)})
if __name__=='__main__':main()
