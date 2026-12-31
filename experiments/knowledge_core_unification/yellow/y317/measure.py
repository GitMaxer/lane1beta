"""Exact full Y311 batch decode on same observed physical archive records."""
import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from ..y268.audit import decode
from ..y287.receipts import paired
from ..y311.archive import pack,unpack,graph
from .batch import unpack_many

def run(d):
    _,checks=paired(d);c=d['capture'];rec=c['recurrent'];*_,pin=graph(rec);assert c['recurrent_pin']==pin
    meta=[];blobs=[];rawblobs=[];observations=[]
    for r in c['rows']:
        a=decode(r['raw']);src=np.array([v['source_map'] for v in r['physiology']],dtype='i1');h=np.array([.5 if v['chemistry'] is None else float(v['chemistry']['global_state'].get('ach',.5)) for v in r['physiology']],dtype='<f8')
        m=dict(owner=c['owner_pin'],source=r['source'],encoder=c['encoder']['sha256'],graph=pin,pins=r['pins'],clock=c['clock'],split=r['split'],cue=r['cue'],gains=r['gains'],sign=r['sign'],raw=r['raw']['sha256'])
        meta.append(m);observations.append((a,src,h));blobs.append(pack(a,src,h,rec,m));rawblobs.append(pack(a,src,h,rec,m,raw_only=True))
    def seq(bb):return [unpack(v,rec,m) for v,m in zip(bb,meta,strict=True)]
    def verify(out):
        for (x,y,z),(a,s,h) in zip(out,observations,strict=True):
            np.testing.assert_array_equal(x.view('<u4'),a.view('<u4'));np.testing.assert_array_equal(y,s);np.testing.assert_array_equal(z.view('<u8'),h.view('<u8'))
    fns={'scalar':lambda:seq(blobs),'batch':lambda:unpack_many(blobs,rec,meta),'raw':lambda:seq(rawblobs),'raw_batch':lambda:unpack_many(rawblobs,rec,meta)}
    for fn in fns.values():verify(fn())
    timers={k:[] for k in fns}
    for i in range(5):
        ks=list(fns);ks=ks[i%len(ks):]+ks[:i%len(ks)]
        for k in ks:
            start=time.perf_counter();out=fns[k]();timers[k].append(time.perf_counter()-start);verify(out)
    rejects=0
    for i in (0,len(blobs)//2,len(blobs)-1):
        m=[*meta];m[i]={**m[i],'source':'stale'}
        b=[*blobs];b[i]=b[i][:-1]
        for bb,mm in ((blobs,m),(b,meta)):
            try:unpack_many(bb,rec,mm)
            except ValueError:rejects+=1
            else:raise AssertionError('not atomic')
    med={k:statistics.median(v) for k,v in timers.items()}
    return dict(seed=c['seed'],scope='complete historical archive decode; not full-system or training',actual_ticks=c['physical_ticks'],additional_ticks=0,records=len(blobs),raw_coordinates=sum(a.size for a,_,_ in observations),compressed_bytes=sum(map(len,blobs)),raw_bytes=sum(map(len,rawblobs)),exact=True,atomic_refusals=rejects,seconds=timers,median_seconds=med,scalar_to_batch=med['scalar']/med['batch'],raw_to_batch=med['raw']/med['batch'],raw_batch_to_batch=med['raw_batch']/med['batch'],qualified=rejects==6 and med['scalar']/med['batch']>=1.5)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(f.read_text())) for f in a.paths];print([(v['seed'],v['scalar_to_batch'],v['raw_to_batch'],v['qualified']) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
