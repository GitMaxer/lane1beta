"""Actual signed event pairs exact precision audit, and integer chart predictor control."""
import argparse,json,struct,zlib
from pathlib import Path
import numpy as np
from ..y268.audit import decode
from ..y272.identify import paired as paired272
from ..y280.receipts import paired as paired280
from ..y297.chart import directions
from .codec import pack,unpack,MAGIC,MODES,plane

def run(d):
    c=d['capture'];seed=c['seed'];_,checks=(paired272(d) if seed in (21701,21703,21707) else paired280(d));assert not checks['refused']
    pairs={}
    for r in c['rows']:pairs.setdefault((r['split'],r['source'],r['gains'][1]),{})[r['sign']]=r
    result={}
    for lane in ('raw','vectors'):
        v=dict(records=0,coords=0,exact32=0,exceptions=0,adaptive_bytes=0,raw_only_bytes=0,stale=0,corrupt=0,modes={k:0 for k in MODES})
        for (split,source,gain),rr in pairs.items():
            a,b=rr[-1],rr[1];i=np.flatnonzero(np.asarray(a['winners'])>0);assert np.array_equal(i,np.flatnonzero(np.asarray(b['winners'])>0))
            x=(decode(b[lane])[i].astype('<f8')-decode(a[lane])[i].astype('<f8'))/2
            meta=dict(owner=c['owner_pin'],encoder=c['encoder']['sha256'],source=source,pins=a['pins'],lane=lane,clock=c['clock'],split=split,cue=a['cue'],gain=gain,ticks=(i+1).tolist(),minus=a[lane]['sha256'],plus=b[lane]['sha256'])
            p=pack(x,meta);q=pack(x,meta,raw_only=True)
            np.testing.assert_array_equal(unpack(p,meta).view('<u8'),x.view('<u8'));np.testing.assert_array_equal(unpack(q,meta).view('<u8'),x.view('<u8'))
            same=x.astype('<f4').astype('<f8').view('<u8')==x.view('<u8')
            v['records']+=1;v['coords']+=x.size;v['exact32']+=int(same.sum());v['exceptions']+=int((~same).sum());v['adaptive_bytes']+=len(p);v['raw_only_bytes']+=len(q)
            _,_,_,mode,_,_=struct.unpack_from('<6I',p,len(MAGIC));v['modes'][MODES[mode]]+=1
            for key,blob,m in [('stale',p,{**meta,'pins':['stale']}),('corrupt',p[:-33]+bytes([p[-33]^1])+p[-32:],meta)]:
                try:unpack(blob,m)
                except ValueError:v[key]+=1
                else:raise AssertionError(key)
        result[lane]=v
    output=dict(seed=seed,physical_ticks=c['physical_ticks'],lanes=result)
    if seed in (21911,21913,21917):
        # Separate payload-only comparison, no advantage attributed to metadata.
        rows=[]
        for (split,s,g),rr in pairs.items():
            a,b=rr[-1],rr[1];idx=np.flatnonzero(np.asarray(a['winners'])[4:]>0)+4
            x=(decode(b['raw'])[idx].astype('<f8')-decode(a['raw'])[idx].astype('<f8'))/2;rows.append((split,s,x))
        fit=[r for r in rows if r[0]=='fit'];names=list(dict.fromkeys(r[1] for r in fit))
        D=directions(np.vstack([r[2][:3] for r in fit if r[1] in names[:4]]),2);Q=directions(np.vstack([r[2][3:] for r in fit if r[1] in names[4:]]),2,D)
        U=np.column_stack([D,Q]);scale=1<<20;ui=np.rint(U*scale).astype('<i4');numeric=raw32=raw64=0;coords=0
        def size(x):return min(len(zlib.compress(x.tobytes(),9)),len(zlib.compress(plane(x),9)))
        for _,_,x in rows:
            # Prediction is strictly integer dot followed by power-of-two exact scale,
            # then XOR correction. It is not a prediction of absent dynamics.
            z=np.rint(x@U*scale).astype('<i4');p=z.astype('<i8')@ui.astype('<i8').T;assert np.max(abs(p))<2**53
            v=p.astype('<f8')/scale**2;xor=v.view('<u8')^x.view('<u8')
            np.testing.assert_array_equal((v.view('<u8')^xor),x.view('<u8'))
            f=x.astype('<f4');assert np.array_equal(f.astype('<f8').view('<u8'),x.view('<u8'))
            numeric+=size(z)+size(xor);raw32+=size(f);raw64+=size(x);coords+=x.size
        output['chart_control']=dict(coords=coords,integer_basis_bytes=ui.nbytes,coefficient_plus_xor=numeric,raw32=raw32,raw64=raw64)
    return output
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(f.read_text())) for f in a.paths];tot={lane:{k:sum(r['lanes'][lane][k] for r in res) for k in res[0]['lanes'][lane] if k!='modes'} for lane in ('raw','vectors')}
    a.out.write_text(json.dumps(dict(rows=res,totals=tot),indent=2,sort_keys=True,allow_nan=False)+'\n');print(tot,[r.get('chart_control') for r in res if 'chart_control' in r])
if __name__=='__main__':main()
