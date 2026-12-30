"""Lossless bounded canonical JSONL native evidence archive.
Immutable record order/bytes, no training or authority semantics.
Deduplicate exact decoded binary fields, preserve original raw SHA.
"""
import argparse,base64,hashlib,json,os,tempfile,zipfile
from pathlib import Path
KEYS={'b64','score_f32_b64'}
MARK='$native_b64'
MAX_RAW=450*1024**2
MAX_BLOB=16*1024**2
MAX_ROWS=200_000
MAX_REFS=200_000
FORMAT='yellow-native-receipts-v1'
def req(v,m):
    if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(r):return json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n'
def pack(src,dst):
    req(not Path(dst).exists(),'unique destination')
    raw_sha=hashlib.sha256();seen=set();rows=raw_bytes=refs=0
    with tempfile.TemporaryFile()as spool,zipfile.ZipFile(dst,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5)as z:
        def transform(v):
            nonlocal refs
            if type(v)is list:return [transform(x)for x in v]
            if type(v)is dict:
                req(MARK not in v,'reserved marker collision')
                out={}
                for k,x in v.items():
                    if k in KEYS and type(x)is str:
                        b=base64.b64decode(x,validate=True)
                        req(len(b)<=MAX_BLOB and base64.b64encode(b).decode()==x,'bounded canonical base64')
                        h=sha(b);refs+=1;req(refs<=MAX_REFS,'reference cap')
                        name='blobs/'+h
                        if h in seen:req(z.read(name)==b,'digest collision')
                        else:z.writestr(name,b);seen.add(h)
                        out[k]={MARK:h,'size':len(b)}
                    else:out[k]=transform(x)
                return out
            return v
        with open(src,'rb')as f:
            for l in f:
                rows+=1;raw_bytes+=len(l);req(rows<=MAX_ROWS and raw_bytes<=MAX_RAW,'raw cap')
                raw_sha.update(l);obj=json.loads(l);req(canon(obj)==l,'noncanonical bridge input')
                spool.write(canon(transform(obj)))
        req(rows>0,'nonempty raw evidence')
        spool.seek(0)
        with z.open('rows.jsonl','w')as w:
            while b:=spool.read(1024**2):w.write(b)
        meta=dict(format=FORMAT,raw_sha256=raw_sha.hexdigest(),raw_bytes=raw_bytes,rows=rows,refs=refs,unique_blobs=len(seen))
        z.writestr('manifest.json',canon(meta))
    return meta

def unpack(src,dst):
    req(not Path(dst).exists(),'unique destination')
    raw_sha=hashlib.sha256();counts=dict(rows=0,raw_bytes=0,refs=0);seen=set()
    with zipfile.ZipFile(src,'r')as z:
        names=z.namelist();req(len(names)==len(set(names))and len(names)<=MAX_REFS+2,'bounded unique ZIP inventory')
        req(z.getinfo('manifest.json').file_size<=4096 and z.getinfo('rows.jsonl').file_size<=MAX_RAW,'bounded record manifest')
        meta=json.loads(z.read('manifest.json'));req(meta.get('format')==FORMAT and type(meta['raw_bytes'])is int and 0<meta['raw_bytes']<=MAX_RAW and type(meta['rows'])is int and 0<meta['rows']<=MAX_ROWS and type(meta['refs'])is int and 0<=meta['refs']<=MAX_REFS and type(meta['unique_blobs'])is int and 0<=meta['unique_blobs']<=MAX_REFS,'valid manifest and caps')
        def transform(v):
            if type(v)is list:return [transform(x)for x in v]
            if type(v)is not dict:return v
            req(MARK not in v,'marker outside typed binary key')
            out={}
            for k,x in v.items():
                if k in KEYS and type(x)is dict and set(x)=={MARK,'size'}:
                    h=x[MARK];size=x['size'];req(type(h)is str and len(h)==64 and all(t in '0123456789abcdef'for t in h)and type(size)is int and 0<=size<=MAX_BLOB,'bounded marker')
                    name='blobs/'+h;req(z.getinfo(name).file_size==size,'blob size')
                    b=z.read(name);req(sha(b)==h,'blob digest');out[k]=base64.b64encode(b).decode()
                    counts['refs']+=1;seen.add(h);req(counts['refs']<=MAX_REFS,'reference cap')
                else:out[k]=transform(x)
            return out
        # Write staging output; only rename after full integrity verified.
        fd,tmp=tempfile.mkstemp(dir=Path(dst).parent,prefix='.receipt-')
        try:
            with os.fdopen(fd,'wb')as out,z.open('rows.jsonl')as f:
                for l in f:
                    obj=json.loads(l);req(canon(obj)==l,'canonical archive row')
                    line=canon(transform(obj));counts['rows']+=1;counts['raw_bytes']+=len(line)
                    req(counts['rows']<=meta['rows']and counts['raw_bytes']<=meta['raw_bytes'],'declared raw cap')
                    raw_sha.update(line);out.write(line)
            req(all(meta[k]==v for k,v in counts.items())and meta['unique_blobs']==len(seen)and meta['raw_sha256']==raw_sha.hexdigest(),'complete exact original raw SHA')
            req(set(names)=={'manifest.json','rows.jsonl'}|{'blobs/'+h for h in seen},'no unreferenced archive members')
            os.link(tmp,dst)
        finally:os.unlink(tmp)
    return meta
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('pack','unpack'));p.add_argument('src',type=Path);p.add_argument('dst',type=Path);a=p.parse_args()
    print(json.dumps((pack if a.action=='pack'else unpack)(a.src,a.dst),sort_keys=True))
if __name__=='__main__':main()
