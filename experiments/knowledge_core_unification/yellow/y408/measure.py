import argparse,json,time,statistics
from pathlib import Path
from .seek import reblock,Reader
from ..y406.archive import decode

def main():
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('pins',type=Path);p.add_argument('--dir',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();old=a.source.read_bytes();pins=json.loads(a.pins.read_text());a.dir.mkdir(exist_ok=True,parents=True)
 t=time.perf_counter();original=dict(decode(old,expected=pins));whole=time.perf_counter()-t;out=[]
 for block in (262144,1048576,4194304):
    start=time.perf_counter();data=reblock(old,block);prep=time.perf_counter()-start;path=a.dir/f'{block}.bin';path.write_bytes(data);rows=[]
    for name,pin in pins.items():
        start=time.perf_counter();r=Reader(path);v,rec=r.read(name,pin);seconds=time.perf_counter()-start;assert v==original[name];rows.append(dict(name=name,seconds=seconds,**rec))
    out.append(dict(block_bytes=block,archive_bytes=len(data),reblock_seconds=prep,median_single_read_seconds=statistics.median(v['seconds'] for v in rows),rows=rows))
 a.out.write_text(json.dumps(dict(source_bytes=len(old),whole_decode_seconds=whole,exact_files=len(original),candidates=out),sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
