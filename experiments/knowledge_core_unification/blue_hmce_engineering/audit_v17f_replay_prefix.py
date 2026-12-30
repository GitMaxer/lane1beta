#!/usr/bin/env python3
"""Compare previously interrupted actual observable prefix to infrastructure replay."""
import argparse,gzip,json,hashlib,zlib
from pathlib import Path
from audit_v17f_actual import witness,need,sha
def old_free(parts):
    d=zlib.decompressobj(16+zlib.MAX_WBITS);pending=b'';h=hashlib.sha256();out={}
    def feed(b):
        nonlocal pending
        pending+=b;s=pending.split(b'\n');pending=s.pop()
        for l in s:
            z=json.loads(l)
            if z.get('stage')=='v17_actual_free':out[(z['tag'],z['source_instance_sha'])]=witness(z)
    for p in parts:
        with p.open('rb')as f:
            for b in iter(lambda:f.read(1<<20),b''):h.update(b);feed(d.decompress(b))
    feed(d.flush());need(not d.eof and len(pending)==0 and h.hexdigest()=='2cf193db443680265569a8045fe85c9efe9e24398ede1556a9ff0f19172f15a4' and len(out)==131,'exact interrupted complete observable prefix');return out
def compare(parts,replay):
    old=old_free(parts);rows=[]
    with gzip.open(replay,'rt')as f:
        for l in f:
            z=json.loads(l);k=(z.get('tag'),z.get('source_instance_sha'))
            if z.get('stage')=='v17_actual_free'and k in old:
                a=witness(z);b=old[k];diff=[x for x in a if a[x]!=b[x]];rows.append(dict(tag=k[0],source=k[1],exact=not diff,different=diff))
    need(len(rows)==len(old)==131,'complete prior observable prefix on replay')
    return dict(n=len(rows),exact=sum(r['exact']for r in rows),rows=rows,scope='Exposed seed infrastructure replay, same frozen code. Compare actual score/decisions/ticks/physical input+Mesh+spikes/current W/selected cue, not historical raw owner or independent seed efficacy.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('parts',nargs='+',type=Path);p.add_argument('--replay',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=compare(a.parts,a.replay);a.out.write_text(json.dumps(z,sort_keys=True,indent=2)+'\n');print({k:v for k,v in z.items()if k!='rows'})
