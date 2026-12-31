"""Owner-scoped snapshot/dedup/transaction audit over six actual native captures."""
import argparse,json,struct,zlib,time
from pathlib import Path
import numpy as np
from .bank import Bank
from ..y275.archive import pack as pack_row
from ..y268.audit import decode

def reject(f):
    try:f()
    except ValueError:return 1
    raise AssertionError('stale/invalid accepted')

def run(path):
    c=json.loads(path.read_text())['capture'];owner=c['owner_pin'];enc=c['encoder']['sha256']
    b=Bank(owner,enc);groups={};baseline=[];actual_ticks=0
    for r in c['rows']:
        src=r['source'];sm=dict(pins=r['pins'],cue=r['cue'],ids=r['ids'],split=r['split'])
        rm=dict(clock=c['clock'],gains=r['gains'],sign=r.get('sign'))
        x=decode(r['vectors']);w=np.asarray(r['winners'],dtype='u1')
        if src in groups:assert groups[src][0]==sm
        else:groups[src]=(sm,[])
        groups[src][1].append((rm,x,w));actual_ticks+=len(x)
        row=pack_row(x,w,dict(owner=owner,encoder=enc,source=src,**sm,**rm))
        baseline.append(struct.pack('<I',len(row))+row)
    assert c['physical_ticks']==actual_ticks
    start=time.perf_counter()
    for src,(sm,records) in groups.items():b.replace(src,0,sm,records,expected_root=b.root)
    construct=time.perf_counter()-start;root=b.root;blob=b.serialize();v1=b.serialize(1);base=b''.join(baseline)
    assert Bank.load(v1,expected_owner=owner,expected_encoder=enc,expected_root=root).serialize()==blob
    start=time.perf_counter();loaded=Bank.load(blob,expected_owner=owner,expected_encoder=enc,expected_root=root);loadtime=time.perf_counter()-start
    assert loaded.serialize()==blob and loaded.counts()==b.counts()
    checks=0;rows=0
    for src,(sm,records) in groups.items():
        for rm,x,w in records:
            a,v=loaded.read(src,0,rm,expected_root=root,expected_meta=sm)
            np.testing.assert_array_equal(a.view('<u4'),x.view('<u4'));np.testing.assert_array_equal(v,w)
            checks+=x.size;rows+=1
    # Owner must come from an independently trusted live runtime receipt, not snapshot metadata.
    invalid=reject(lambda:Bank.load(blob,expected_owner='wrong',expected_encoder=enc,expected_root=root))
    corrupt=reject(lambda:Bank.load(blob[:-1]+bytes([blob[-1]^1]),expected_owner=owner,expected_encoder=enc,expected_root=root))
    # Replace the first source with the same exact observed payload but new logical revision.
    # This is a storage lifecycle test, not a new factual source observation.
    names=list(groups);src=names[0];sm,records=groups[src]
    loaded.replace(src,1,sm,records,expected_root=loaded.root)
    rm,x,w=records[0];invalid+=reject(lambda:loaded.read(src,0,rm,expected_root=loaded.root,expected_meta=sm))
    for rm,x,w in records:
        a,v=loaded.read(src,1,rm,expected_root=loaded.root,expected_meta=sm)
        np.testing.assert_array_equal(a.view('<u4'),x.view('<u4'));np.testing.assert_array_equal(v,w)
    invalid+=reject(lambda:loaded.replace(src,1,sm,records,expected_root=loaded.root))
    assert loaded.counts()==b.counts()
    neighbor_checks=0;revoked=0
    for i,src in enumerate(names):
        sm,records=groups[src];revision=1 if i==0 else 0;prior=loaded.root
        loaded.revoke(src,revision,expected_root=prior);revoked+=1
        invalid+=reject(lambda:loaded.read(src,revision,records[0][0],expected_root=loaded.root,expected_meta=sm))
        invalid+=reject(lambda:loaded.revoke(src,revision,expected_root=prior))
        if i+1<len(names):
            other=names[i+1];om,ors=groups[other]
            for rm,x,w in ors:
                a,v=loaded.read(other,0,rm,expected_root=loaded.root,expected_meta=om)
                np.testing.assert_array_equal(a.view('<u4'),x.view('<u4'));np.testing.assert_array_equal(v,w);neighbor_checks+=x.size
    assert loaded.counts()==dict(sources=0,blocks=0,references=0,tombstones=len(names))
    tomb=loaded.serialize();after=Bank.load(tomb,expected_owner=owner,expected_encoder=enc,expected_root=loaded.root);assert after.counts()==loaded.counts()
    return dict(seed=c['seed'],ticks=actual_ticks,rows=rows,bitwise_checks=checks,neighbor_checks=neighbor_checks,revoked=revoked,
                stale_refused=invalid,corrupt_refused=corrupt,**b.counts(),row_archive_bytes=len(base),bank_bytes=len(blob),
                row_archive_zlib=len(zlib.compress(base,9)),bank_v1_bytes=len(v1),bank_v1_zlib=len(zlib.compress(v1,9)),bank_zlib=len(zlib.compress(blob,9)),construct_seconds=construct,load_seconds=loadtime,tombstone_bytes=len(tomb))

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows=[run(v) for v in a.paths];out=dict(rows=rows,totals={k:sum(r[k] for r in rows) for k in rows[0] if k!='seed'})
    print(out['totals']);a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
