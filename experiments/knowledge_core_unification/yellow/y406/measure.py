from __future__ import annotations
import argparse,json,time,zlib,hashlib
from pathlib import Path
from .archive import encode,decode

def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--archive',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 files=[(f'{x.parent.name}/{x.name}',x.read_bytes()) for x in a.paths];raw=sum(len(v) for k,v in files)
 t=time.perf_counter();ind=sum(len(zlib.compress(v,6)) for k,v in files);ind_time=time.perf_counter()-t
 t=time.perf_counter();solid=len(zlib.compress(b''.join(v for k,v in files),6));solid_time=time.perf_counter()-t
 t=time.perf_counter();blob,m=encode(files);encode_time=time.perf_counter()-t
 t=time.perf_counter();restored=decode(blob);decode_time=time.perf_counter()-t
 assert restored==files
 a.archive.write_bytes(blob);r=dict(files=[dict(name=k,size=len(v),sha256=hashlib.sha256(v).hexdigest()) for k,v in files],raw_bytes=raw,individual_zlib_bytes=ind,solid_zlib_bytes=solid,archive_sha256=hashlib.sha256(blob).hexdigest(),individual_zlib_seconds=ind_time,solid_zlib_seconds=solid_time,encode_seconds=encode_time,decode_seconds=decode_time,bitwise_exact=True,**m)
 a.out.write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
