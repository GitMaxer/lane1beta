"""Seekable block archive re-layout of exact Y406 typed receipts.
Opaque local payload remains local; external raw pins required for reads.
"""
from __future__ import annotations
import base64,json,struct,zlib
from pathlib import Path
from ..y406.archive import MAGIC as OLD,MAX,REF,sha,compact,rawjson,receipt,_inflate
MAGIC=b'Y408SK01';PREFIX=56

def reblock(old,block_bytes):
    if type(block_bytes) is not int or not 65536<=block_bytes<=16*1024*1024:raise ValueError('block bound')
    if len(old)<104 or old[:8]!=OLD:raise ValueError('source archive header')
    n1,n2,k1,k2=struct.unpack('>QQQQ',old[8:40]);
    if len(old)!=104+k1+k2:raise ValueError('source archive size')
    a=_inflate(old[104:104+k1],n1);b=_inflate(old[104+k1:],n2)
    if sha(a)!=old[40:72].hex() or sha(b)!=old[72:104].hex():raise ValueError('source archive integrity')
    m=json.loads(a);body=bytearray();blocks=[];entries=[];files={};pool=bytearray();offset=0
    def section(raw):
        data=zlib.compress(raw,6);r=dict(offset=len(body),compressed=len(data),size=len(raw),sha256=sha(raw));body.extend(data);return r
    def flush():
        nonlocal pool
        if pool:blocks.append(section(pool));pool=bytearray()
    for e in m['entries']:
        if e['offset']!=offset or not 0<e['size']<=len(b)-offset:raise ValueError('source pool index')
        data=b[offset:offset+e['size']];offset+=e['size']
        if sha(data)!=e['sha256']:raise ValueError('source receipt hash')
        if pool and len(pool)+len(data)>block_bytes:flush()
        entries.append(dict(dtype=e['dtype'],shape=e['shape'],sha256=e['sha256'],block=len(blocks),offset=len(pool),size=len(data)));pool.extend(data)
    if offset!=len(b):raise ValueError('source pool coverage')
    flush()
    for f in m['files']:
        if f['name'] in files:raise ValueError('duplicate file')
        files[f['name']]=dict(raw_size=f['size'],raw_sha256=f['sha256'],tree=section(compact(f['tree'])))
    raw=compact(dict(blocks=blocks,entries=entries,files=files,source_archive_sha256=sha(old),block_bytes=block_bytes));head=zlib.compress(raw,6)
    return MAGIC+struct.pack('>QQ',len(raw),len(head))+bytes.fromhex(sha(raw))+head+body

class Reader:
    def __init__(self,path):
        self.path=Path(path);self.meta_bytes=0
        with self.path.open('rb') as f:
            h=f.read(PREFIX)
            if len(h)!=PREFIX or h[:8]!=MAGIC:raise ValueError('seekable header')
            n,k=struct.unpack('>QQ',h[8:24]);self.data_start=PREFIX+k
            if k>MAX or self.data_start>self.path.stat().st_size:raise ValueError('seekable header size')
            raw=_inflate(f.read(k),n)
            if sha(raw)!=h[24:56].hex():raise ValueError('seekable header hash')
            self.meta_bytes=PREFIX+k;self.meta=json.loads(raw)
        sections=self.meta['blocks']+[v['tree'] for v in self.meta['files'].values()]
        end=0
        for s in sorted(sections,key=lambda x:x['offset']):
            if type(s['offset']) is not int or s['offset']!=end or type(s['compressed']) is not int or not 0<s['compressed']<=MAX:raise ValueError('seekable section inventory')
            end+=s['compressed']
        if self.data_start+end!=self.path.stat().st_size:raise ValueError('seekable body length')
    def read(self,name,expected):
        if type(expected) is not dict or set(expected)!={'size','sha256'}:raise ValueError('external file pin required')
        fdesc=self.meta['files'].get(name)
        if fdesc is None or fdesc['raw_size']!=expected['size'] or fdesc['raw_sha256']!=expected['sha256']:raise ValueError('external file mismatch')
        cache={};decoded_refs={};nread=self.meta_bytes
        with self.path.open('rb') as f:
            def section(s):
                nonlocal nread
                f.seek(self.data_start+s['offset']);compressed=f.read(s['compressed']);nread+=len(compressed)
                raw=_inflate(compressed,s['size'])
                if sha(raw)!=s['sha256']:raise ValueError('section hash mismatch')
                return raw
            tree=json.loads(section(fdesc['tree']));entries=self.meta['entries'];blocks=self.meta['blocks']
            def walk(x):
                if type(x) is list:return [walk(v) for v in x]
                if type(x) is not dict:return x
                if REF in x:
                    i=x[REF]
                    if type(i) is not int or not 0<=i<len(entries) or set(x)!={REF}:raise ValueError('invalid seek reference')
                    if i not in decoded_refs:
                        e=entries[i];j=e['block']
                        if type(j) is not int or not 0<=j<len(blocks):raise ValueError('block index')
                        if j not in cache:cache[j]=section(blocks[j])
                        offset=e['offset'];size=e['size'];b=cache[j]
                        if type(offset) is not int or type(size) is not int or not 0<=offset<len(b) or not 0<size<=len(b)-offset:raise ValueError('receipt bounds')
                        value=dict(dtype=e['dtype'],shape=e['shape'],sha256=e['sha256'],base64=base64.b64encode(b[offset:offset+size]).decode());receipt(value);decoded_refs[i]=value
                    return decoded_refs[i].copy()
                return {k:walk(v) for k,v in x.items()}
            raw=rawjson(walk(tree))
        if len(raw)!=expected['size'] or sha(raw)!=expected['sha256']:raise ValueError('external reconstructed file mismatch')
        return raw,dict(bytes_read=nread,blocks_read=len(cache),blocks_total=len(self.meta['blocks']),unique_receipts=len(decoded_refs))
