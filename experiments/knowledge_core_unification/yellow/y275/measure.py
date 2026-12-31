"""Lossless physical projection archive audit on real Y268 and Y272 receipts."""
import argparse,json,struct,zlib
from pathlib import Path
from hashlib import sha256
import numpy as np
from .archive import pack,Archive,meta_bytes,MAGIC
from ..y268.audit import decode

def one(path):
    d=json.loads(path.read_text());c=d['capture'];result=dict(seed=c['seed'],frames=0,silent=0,rows=0,bitwise_checks=0,dense_bytes=0,sparse_bytes=0,dense_zlib=0,sparse_zlib=0,source_refused=0,corrupt_refused=0)
    for r in c['rows']:
        a=decode(r['vectors']);w=np.array(r['winners'],dtype=np.uint8)
        m=dict(owner=c['owner_pin'],source=r['source'],encoder=c['encoder']['sha256'],clock=c['clock'],split=r['split'],cue=r['cue'],gains=r['gains'],sign=r.get('sign'),pins=r['pins'])
        b=pack(a,w,m);v=Archive(b,m)
        np.testing.assert_array_equal(v.winners,w);np.testing.assert_array_equal(v.dense().view('<u4'),a.view('<u4'))
        for i in range(len(a)):np.testing.assert_array_equal(v.at(i).view('<u4'),a[i].view('<u4'))
        head=MAGIC+struct.pack('<II',len(a),len(meta_bytes(m)))+meta_bytes(m)+w.tobytes()
        dense=head+a.tobytes()+sha256(a.tobytes()).digest();dense+=sha256(dense).digest()
        result['frames']+=len(a);result['silent']+=int((w==0).sum());result['rows']+=1;result['bitwise_checks']+=len(a)*256
        result['dense_bytes']+=len(dense);result['sparse_bytes']+=len(b)
        result['dense_zlib']+=len(zlib.compress(dense,9));result['sparse_zlib']+=len(zlib.compress(b,9))
        try:Archive(b,{**m,'owner':m['owner']+'stale'})
        except ValueError:result['source_refused']+=1
        else:raise AssertionError('stale accepted')
        try:Archive(b[:len(b)//2]+bytes([b[len(b)//2]^1])+b[len(b)//2+1:],m)
        except ValueError:result['corrupt_refused']+=1
        else:raise AssertionError('corruption accepted')
    assert result['frames']==c['physical_ticks']
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows=[one(v) for v in a.paths];tot={k:sum(r[k] for r in rows) for k in rows[0] if k!='seed'}
    out=dict(rows=rows,totals=tot);print(tot)
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
