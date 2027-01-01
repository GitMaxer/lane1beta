"""Independent exact ordinal capacity and unknown corruption pressure panel."""
from pathlib import Path
import json
from time import perf_counter
import numpy as np
from .hybrid_erasure_benchmark import make,_error
from .hybrid_erasure_codec import PageSeal,PARITY,INTERLEAVED,physical_order,decode_page

SEEDS=(20903,20909,20921)

def panel(seed,width,mode):
    body,slots,truth=make(seed,12);n=sum(s.mask.bit_count() for s in slots)
    seal,original=PageSeal.capture(body,slots,width,seed,mode);r=seal.config.parity
    order=physical_order(seal.config,n);ordinal=np.flatnonzero(order<n+r);rng=np.random.default_rng(seed+width*13)
    rows=[]
    for count in (r-1,r,r+1):
        for trial in range(8):
            lost=rng.choice(ordinal,count,replace=False);packet=original.copy();packet[lost]=np.nan
            t=perf_counter();status,found=seal.recover(packet);elapsed=perf_counter()-t
            rows.append(dict(kind='known-ordinal',count=count,status=status,error=_error(slots,found,truth),time_ms=elapsed*1000))
    for count in (r-1,r):
        for trial in range(8):
            lost=rng.choice(ordinal,count,replace=False);packet=original.copy();packet[lost]=np.nan
            surviving=np.setdiff1d(ordinal,lost);corrupt=int(rng.choice(surviving));logical=int(order[corrupt]);scale=63 if logical<n else 256;symbol=int(round(packet[corrupt]*scale));packet[corrupt]=((symbol+1)%(scale+1))/scale
            decoded=decode_page(slots,seal.config,packet);status,found=seal.recover(packet)
            rows.append(dict(kind='mixed-unknown-ordinal',count=count,status=status,error=_error(slots,found,truth),geometry_error=_error(slots,decoded,truth)))
    return dict(seed=seed,width=width,mode=mode,parity=r,allocation=seal.allocation(),rows=rows)

if __name__=='__main__':
    result=[panel(seed,width,mode) for seed in SEEDS for width in (256,512) for mode in (PARITY,INTERLEAVED)]
    Path(__file__).with_name('hybrid_erasure_capacity_results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('panels',len(result),'known',sum(x['status']=='recovered' for p in result for x in p['rows'] if x['kind']=='known-ordinal'),'unknown accepted',sum(x['status']=='recovered' for p in result for x in p['rows'] if x['kind']=='mixed-unknown-ordinal'))
