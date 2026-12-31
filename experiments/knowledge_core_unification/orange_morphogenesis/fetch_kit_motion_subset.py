"""Private official KIT research subset: exact range, CRC, pinned archive
ETag, no raw C3D or public data redistribution."""
import argparse,concurrent.futures,hashlib,json,random,struct,time,urllib.request,zlib
from pathlib import Path
URL='https://motion-annotation.humanoids.kit.edu/static/downloads/2017-06-22.zip'
SIZE=4159992190;ETAG='"594b41dd-f7f4717e"';CD_OFFSET=4158933603;CD_SIZE=1058489
def entries(path):
    data=path.read_bytes()[:CD_SIZE];i=0;out={}
    while i<len(data):
        a=struct.unpack_from('<4s6H3L5H2L',data,i)
        assert a[0]==b'PK\x01\x02'
        n,e,c=a[10:13];name=data[i+46:i+46+n].decode('utf8')
        crc,cs,us,off=a[7],a[8],a[9],a[-1]
        if 0xffffffff in (cs,us,off):
            extra=data[i+46+n:i+46+n+e];j=0;z=None
            while j<len(extra):
                tag,length=struct.unpack_from('<HH',extra,j);val=extra[j+4:j+4+length];j+=4+length
                if tag==1:z=iter(struct.unpack('<'+'Q'*(len(val)//8),val));break
            assert z is not None
            if us==0xffffffff:us=next(z)
            if cs==0xffffffff:cs=next(z)
            if off==0xffffffff:off=next(z)
        assert 0<=off<SIZE
        out[name]=(crc,cs,us,off,a[4])
        i+=46+n+e+c
    assert len(out)==15644 and i==len(data)
    return out
def fetch(name,ent,root):
    crc,cs,us,off,method=ent
    target=root/name
    if target.exists():
        d=target.read_bytes()
        if len(d)==us and zlib.crc32(d)==crc:return hashlib.sha256(d).hexdigest()
    hi=min(SIZE-1,off+cs+30+len(name.encode())+4096)
    for attempt in range(3):
        try:
            q=urllib.request.Request(URL,headers={'Range':f'bytes={off}-{hi}','If-Range':ETAG,'User-Agent':'KIT research dataset subset'})
            with urllib.request.urlopen(q,timeout=40) as r:
                assert r.status==206 and r.headers['ETag']==ETAG and r.headers['Content-Range']==f'bytes {off}-{hi}/{SIZE}'
                d=r.read(hi-off+2);assert len(d)==hi-off+1
            h=struct.unpack_from('<4s5H3L2H',d);assert h[0]==b'PK\x03\x04' and h[3]==method
            n,e=h[-2:];assert d[30:30+n].decode()==name
            enc=d[30+n+e:30+n+e+cs];assert len(enc)==cs
            raw=zlib.decompress(enc,-15) if method==8 else enc
            assert len(raw)==us and zlib.crc32(raw)==crc
            tmp=target.with_suffix(target.suffix+'.tmp');tmp.write_bytes(raw);tmp.replace(target)
            return hashlib.sha256(raw).hexdigest()
        except Exception as exc:
            if attempt==2:raise
            time.sleep(2**attempt)
def main():
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=128);p.add_argument('--assets',type=Path,required=True);a=p.parse_args()
    if not 1<=a.count<=3911:raise ValueError('bounded official sample')
    base=a.assets/'kit-motion';base.mkdir(parents=True,exist_ok=True);root=base/'subset';root.mkdir(exist_ok=True)
    central=base/'central.bin'
    if not central.exists():
        hi=CD_OFFSET+CD_SIZE-1
        q=urllib.request.Request(URL,headers={'Range':f'bytes={CD_OFFSET}-{hi}','If-Range':ETAG,'User-Agent':'KIT research dataset subset'})
        with urllib.request.urlopen(q,timeout=60) as r:
            assert r.status==206 and r.headers['ETag']==ETAG and r.headers['Content-Range']==f'bytes {CD_OFFSET}-{hi}/{SIZE}'
            raw=r.read(CD_SIZE+1);assert len(raw)==CD_SIZE
        central.write_bytes(raw)
    assert hashlib.sha256(central.read_bytes()[:CD_SIZE]).hexdigest()=='881546c5c5ae13a0180b362448f748c0c334fa507ae82da35308e9d015e048e1'
    ent=entries(base/'central.bin');ids=sorted({n.split('_')[0] for n in ent if n.endswith('_annotations.json')});random.Random(186101).shuffle(ids)
    selected=ids[:a.count];manifest={};fail=[]
    def motion(mid):
        out={}
        for suffix in ('annotations.json','meta.json'):
            name=f'{mid}_{suffix}';out[name]=fetch(name,ent[name],root)
        ann=json.loads((root/f'{mid}_annotations.json').read_text())
        if ann:
            name=f'{mid}_mmm.xml';out[name]=fetch(name,ent[name],root)
        return mid,out,len(ann)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as exe:
        futures={exe.submit(motion,mid):mid for mid in selected}
        for fut in concurrent.futures.as_completed(futures):
            try:
                mid,out,n=fut.result();manifest[mid]=dict(files=out,annotations=n)
            except Exception as exc:fail.append((futures[fut],str(exc)))
            if (len(manifest)+len(fail))%10==0:print(len(manifest),len(fail),flush=True)
            out=dict(source=URL,etag=ETAG,archive_bytes=SIZE,central_sha=hashlib.sha256((base/'central.bin').read_bytes()[:CD_SIZE]).hexdigest(),selected=selected,motions=manifest,fail=fail,complete=len(manifest)+len(fail)==len(selected))
            t=base/'subset_manifest.tmp';t.write_text(json.dumps(out,indent=2,sort_keys=True));t.replace(base/'subset_manifest.json')
if __name__=='__main__':main()
