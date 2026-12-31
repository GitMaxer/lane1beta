"""Actual prior receipt bytes only; equal metadata and digest strong compressed controls."""
import argparse,json,struct,zlib,time
from hashlib import sha256
from pathlib import Path
import numpy as np
from .codec import pack,unpack,canonical,MAGIC,MODES
from ..y268.audit import decode

def one(path):
    c=json.loads(path.read_text())['capture'];v=dict(seed=c['seed'],rows=0,ticks=0,coords=0,raw_carry=0,payload=0,direct=0,dense=0,sparse=0,independent_plain=0,stale=0,corrupt=0,encode_s=0.,decode_s=0.,plain_decode_s=0.)
    modes={k:0 for k in MODES}
    for r in c['rows']:
        a=decode(r['raw']);b=decode(r['vectors']);w=np.array(r['winners'],dtype='u1')
        m=dict(owner=c['owner_pin'],source=r['source'],encoder=c['encoder']['sha256'],clock=c['clock'],split=r['split'],cue=r['cue'],gains=r['gains'],sign=r.get('sign'),pins=r['pins'])
        start=time.perf_counter();p=pack(a,b,w,m);v['encode_s']+=time.perf_counter()-start
        start=time.perf_counter();aa,bb,ww=unpack(p,m);v['decode_s']+=time.perf_counter()-start
        np.testing.assert_array_equal(aa.view('<u4'),a.view('<u4'));np.testing.assert_array_equal(bb.view('<u4'),b.view('<u4'));np.testing.assert_array_equal(ww,w)
        mbytes=canonical(m);dense=sha256(a.tobytes()+b.tobytes()).digest()
        for key,payload in [('dense',a.tobytes()+b.tobytes()),('sparse',a.tobytes()+b[w>0].tobytes())]:
            head=MAGIC+struct.pack('<II',len(a),len(mbytes))+mbytes+w.tobytes()+payload+dense
            v[key]+=len(zlib.compress(head+sha256(head).digest(),9))
        # Compare complete compressed envelope against equally scoped strong dense/sparse baseline.
        plain_a=zlib.compress(a.tobytes(),9);plain_b=zlib.compress(b[w>0].tobytes(),9)
        head=MAGIC+struct.pack('<IIBBII',len(a),len(mbytes),0,0,len(plain_a),len(plain_b))+mbytes+w.tobytes()+plain_a+plain_b+dense
        plain=head+sha256(head).digest();v['independent_plain']+=len(zlib.compress(plain,9))
        start=time.perf_counter();pa,pb,pw=unpack(plain,m);v['plain_decode_s']+=time.perf_counter()-start
        np.testing.assert_array_equal(pa.view('<u4'),a.view('<u4'));np.testing.assert_array_equal(pb.view('<u4'),b.view('<u4'))
        v['direct']+=len(p);v['payload']+=len(zlib.compress(p,9));v['rows']+=1;v['ticks']+=len(w);v['coords']+=len(w)*384;v['raw_carry']+=int(np.sum((w==0)&np.any(a!=0,axis=1)))
        _,_,i,j,_,_=struct.unpack_from('<IIBBII',p,len(MAGIC));modes[MODES[i]]+=1;modes[MODES[j]]+=1
        for key,blob,meta in [('stale',p,{**m,'pins':['stale']}),('corrupt',p[:-33]+bytes([p[-33]^1])+p[-32:],m)]:
            try:unpack(blob,meta)
            except ValueError:v[key]+=1
            else:raise AssertionError(key)
    assert c['physical_ticks']==v['ticks']
    return {**v,'modes':modes}

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows=[one(x) for x in a.paths];tot={k:sum(r[k] for r in rows) for k in rows[0] if k not in ('seed','modes')}
    a.out.write_text(json.dumps(dict(rows=rows,totals=tot),indent=2,sort_keys=True)+'\n');print(tot)
if __name__=='__main__':main()
