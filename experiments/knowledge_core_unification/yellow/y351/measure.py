"""Actual native receipt lossless codec comparison."""
import argparse,json,time,zlib,hashlib
from pathlib import Path
import numpy as np
from .codec import encode,decode
def measure(p):
    raw=p.read_bytes();t=time.perf_counter();base=zlib.compress(raw,9);tb=time.perf_counter()-t;t=time.perf_counter();packed,meta=encode(raw);te=time.perf_counter()-t;t=time.perf_counter();restored=decode(packed);td=time.perf_counter()-t
    assert raw==restored
    return dict(receipt=p.name,raw_sha256=hashlib.sha256(raw).hexdigest(),raw_bytes=len(raw),zlib_bytes=len(base),codec_bytes=len(packed),reduction=1-len(packed)/len(base),zlib_seconds=tb,encode_seconds=te,decode_seconds=td,**{k:v for k,v in meta.items() if k!='raw_bytes'})
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[measure(x) for x in a.paths];print([(v['receipt'],v['tokens'],v['unique'],round(v['reduction'],3),round(v['encode_seconds'],2)) for v in res]);m=float(np.median([v['reduction'] for v in res]));a.out.write_text(json.dumps(dict(receipts=res,median_reduction=m,qualified=m>=.05),indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
