"""Actual native event-envelope archive byte comparison; full source-map and ACh retained."""
import argparse,json,struct,time,zlib
from pathlib import Path
import numpy as np
from ..y268.audit import decode
from ..y287.receipts import paired
from .archive import pack,unpack,graph,canonical,MAGIC,MODES
def run(d):
    _,checks=paired(d);c=d['capture'];rec=c['recurrent'];t,w,p,b,pin=graph(rec);assert pin==c['recurrent_pin']
    out=dict(seed=c['seed'],ticks=0,records=0,coords=0,zonal=0,adaptive_bytes=0,strong_raw_bytes=0,stale=0,corrupt=0,pack_s=0.,raw_pack_s=0.,unpack_s=0.,raw_unpack_s=0.,modes={k:0 for k in MODES})
    for r in c['rows']:
        a=decode(r['raw']);src=np.array([v['source_map'] for v in r['physiology']],dtype='i1');h=np.array([.5 if v['chemistry'] is None else float(v['chemistry']['global_state'].get('ach',.5)) for v in r['physiology']],dtype='<f8')
        meta=dict(owner=c['owner_pin'],source=r['source'],encoder=c['encoder']['sha256'],graph=pin,pins=r['pins'],clock=c['clock'],split=r['split'],cue=r['cue'],gains=r['gains'],sign=r['sign'],raw=r['raw']['sha256'])
        start=time.perf_counter();v=pack(a,src,h,rec,meta);out['pack_s']+=time.perf_counter()-start
        start=time.perf_counter();q=pack(a,src,h,rec,meta,raw_only=True);out['raw_pack_s']+=time.perf_counter()-start
        for blob,mode0 in ((v,'unpack_s'),(q,'raw_unpack_s')):
            start=time.perf_counter();x,y,z=unpack(blob,rec,meta);out[mode0]+=time.perf_counter()-start;np.testing.assert_array_equal(x.view('<u4'),a.view('<u4'));np.testing.assert_array_equal(y,src);np.testing.assert_array_equal(z.view('<u8'),h.view('<u8'))
        out['ticks']+=len(a);out['records']+=1;out['coords']+=a.size;out['zonal']+=int(np.sum(src>=0));out['adaptive_bytes']+=len(v);out['strong_raw_bytes']+=len(q)
        mode=struct.unpack_from('<4I',v,len(MAGIC))[2];out['modes'][MODES[mode]]+=1
        for key,z,m in [('stale',v,{**meta,'graph':'stale'}),('corrupt',v[:-33]+bytes([v[-33]^1])+v[-32:],meta)]:
            try:unpack(z,rec,m)
            except ValueError:out[key]+=1
            else:raise AssertionError(key)
    out['graph_numeric_bytes']=t.astype('u1').nbytes+w.nbytes+p.nbytes+8+32
    gb=zlib.compress(canonical(rec),9);assert json.loads(zlib.decompress(gb))==rec;out['graph_bytes']=len(gb)+32
    out['raw_numeric_bytes']=out['coords']*4;out['observed_envelope_numeric_bytes']=out['zonal']*4
    assert out['ticks']==c['physical_ticks']
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(f.read_text())) for f in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
