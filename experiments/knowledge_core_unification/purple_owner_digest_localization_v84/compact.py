"""Publish exact tensor leaf fingerprints and timestamp literals; full owner paths remain replayable."""
import argparse,gzip,json
from pathlib import Path
from compare import stream
from run import need,fsha
def compact(raw,out):
    groups={}
    for arm in ('stock','capture'):
        for label in ('pre','post'):
            p=raw/arm/(label+'.json.gz');h,rows=stream(p);tt=[];timestamps=[];n=0
            for r in rows:
                n+=1
                if r['type']=='tensor':tt.append(r)
                elif r.get('iso_literal') and r['path'] and isinstance(r['path'][-1],list) and r['path'][-1][1]=="'observed_at'":timestamps.append(r)
            need(n==h['owner_paths']and len(tt)==h['tensor_leaves'],'exact compact coverage')
            groups[arm+'/'+label]=dict(header=h,full_manifest_sha=fsha(p),tensor_leaves=tt,observed_at= timestamps)
    with out.open('wb')as f:
        with gzip.GzipFile(fileobj=f,mode='wb',mtime=0,filename='')as gz:gz.write((json.dumps(groups,separators=(',',':'),ensure_ascii=True,allow_nan=False)+'\n').encode())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    compact(a.raw,a.out)
