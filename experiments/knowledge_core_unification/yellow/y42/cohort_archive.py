"""Lossless bounded shared archive for matched native research owners.
Canonical JSONL only; independent per-run raw SHA plus exact row/blob identity.
Does not interpret source authority or modify native runtime.
"""
import argparse,base64,hashlib,json,os,struct,tempfile,zipfile
from pathlib import Path
KEYS={"b64","score_f32_b64"};MARK="$native_b64"
FORMAT="yellow-native-cohort-v1"
MAX_RUNS=12;MAX_RAW=700*1024**2;MAX_BLOB=16*1024**2
MAX_ROWS=200_000;MAX_REFS=400_000;MAX_LINE=32*1024**2
def req(v,m):
    if not v:raise ValueError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def canon(r):return json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False).encode()+b"\n"
def valid_sha(v):return type(v)is str and len(v)==64 and all(c in "0123456789abcdef"for c in v)
def lines(f):
    while l:=f.readline(MAX_LINE+1):
        req(len(l)<=MAX_LINE,"bounded individual record")
        yield l
def copy_stream(a,b):
    while x:=a.read(1024**2):b.write(x)
def pack(paths,dst):
    paths=[Path(p)for p in paths];dst=Path(dst)
    req(0<len(paths)<=MAX_RUNS and len({p.name for p in paths})==len(paths) and not dst.exists(),"bounded unique run names/destination")
    req(all(p.suffix==".jsonl"and p.stat().st_size<=MAX_RAW for p in paths),"bounded raw sources")
    fd,temp=tempfile.mkstemp(dir=dst.parent,prefix=".cohort-");os.close(fd);os.unlink(temp)
    try:
        blobs=set();rowidx={};runs=[];count=0;totalrefs=0
        with tempfile.TemporaryFile()as catalog,zipfile.ZipFile(temp,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=5)as z:
            for n,path in enumerate(paths):
                rawsha=hashlib.sha256();rawbytes=rows=refs=0;runblobs=set()
                def transform(v):
                    nonlocal refs,totalrefs
                    if type(v)is list:return [transform(x)for x in v]
                    if type(v)is not dict:return v
                    req(MARK not in v,"reserved marker collision")
                    out={}
                    for k,x in v.items():
                        if k in KEYS and type(x)is str:
                            b=base64.b64decode(x,validate=True);req(len(b)<=MAX_BLOB and base64.b64encode(b).decode()==x,"canonical bounded b64")
                            h=sha(b);refs+=1;totalrefs+=1;req(refs<=MAX_REFS,"run reference cap")
                            name="blobs/"+h
                            if h in blobs:req(z.read(name)==b,"blob hash collision")
                            else:z.writestr(name,b);blobs.add(h)
                            runblobs.add(h);out[k]={MARK:h,"size":len(b)}
                        else:out[k]=transform(x)
                    return out
                with path.open("rb")as f,tempfile.TemporaryFile()as rw:
                    for l in lines(f):
                        rawbytes+=len(l);rows+=1;req(len(l)<=MAX_LINE and rawbytes<=MAX_RAW and rows<=MAX_ROWS,"raw record cap")
                        rawsha.update(l);obj=json.loads(l);req(canon(obj)==l,"canonical raw records required")
                        # Deduplicate exact original line using SHA, then validate transformed bytes.
                        key=sha(l);ref=canon(transform(obj))
                        if key in rowidx:
                            i,off,length=rowidx[key];catalog.seek(off);req(catalog.read(length)==ref,"row hash collision")
                        else:
                            catalog.seek(0,2);off=catalog.tell();catalog.write(ref);i=count;count+=1;rowidx[key]=(i,off,len(ref))
                        rw.write(struct.pack("<I",i))
                    rw.seek(0)
                    with z.open(f"runs/{n}.index","w")as w:copy_stream(rw,w)
                req(rows>0,"nonempty raw run")
                runs.append(dict(name=path.name,raw_sha256=rawsha.hexdigest(),raw_bytes=rawbytes,rows=rows,refs=refs,unique_blobs=len(runblobs)))
            catalog.seek(0)
            with z.open("catalog.jsonl","w")as w:copy_stream(catalog,w)
            meta=dict(format=FORMAT,runs=runs,catalog_rows=count,unique_blobs=len(blobs),total_refs=totalrefs)
            z.writestr("manifest.json",canon(meta))
        os.link(temp,dst)
    finally:
        if os.path.exists(temp):os.unlink(temp)
    return meta
def unpack(src,outdir):
    outdir=Path(outdir);req(outdir.is_dir(),"existing output directory")
    with zipfile.ZipFile(src,"r")as z,tempfile.TemporaryFile()as cat:
        names=z.namelist();req(len(names)==len(set(names))and len(names)<=MAX_RUNS*MAX_REFS+MAX_RUNS+2,"bounded ZIP member inventory")
        req(z.getinfo("manifest.json").file_size<=32768,"bounded manifest")
        meta=json.loads(z.read("manifest.json"));runs=meta.get("runs")
        req(meta.get("format")==FORMAT and type(runs)is list and 0<len(runs)<=MAX_RUNS and 0<meta["catalog_rows"]<=len(runs)*MAX_ROWS and 0<=meta["unique_blobs"]<=len(runs)*MAX_REFS and type(meta["total_refs"])is int and 0<=meta["total_refs"]<=len(runs)*MAX_REFS,"valid cohort manifest")
        seenruns=set()
        for r in runs:
            name=r["name"];req(type(name)is str and Path(name).name==name and name.endswith(".jsonl")and name not in seenruns and not (outdir/name).exists(),"unique safe destination")
            seenruns.add(name);req(valid_sha(r["raw_sha256"])and type(r["raw_bytes"])is int and 0<r["raw_bytes"]<=MAX_RAW and type(r["rows"])is int and 0<r["rows"]<=MAX_ROWS and type(r["refs"])is int and 0<=r["refs"]<=MAX_REFS and 0<=r["unique_blobs"]<=r["refs"],"bounded run manifest")
        req(z.getinfo("catalog.jsonl").file_size<=sum(r["raw_bytes"]+128*r["refs"]for r in runs),"catalog bounded by raw bytes plus marker overhead")
        offsets=[]
        with z.open("catalog.jsonl")as f:
            for l in lines(f):
                req(len(l)<=MAX_LINE and len(offsets)<meta["catalog_rows"],"catalog row cap")
                obj=json.loads(l);req(canon(obj)==l,"canonical catalog row")
                offsets.append((cat.tell(),len(l)));cat.write(l)
        req(len(offsets)==meta["catalog_rows"],"exact catalog inventory")
        staged=[];usedrows=set();usedblobs=set();allrefs=0
        try:
            for n,r in enumerate(runs):
                req(z.getinfo(f"runs/{n}.index").file_size==4*r["rows"],"exact bounded row index")
                rawsha=hashlib.sha256();rawbytes=refs=0;runblobs=set()
                def transform(v):
                    nonlocal refs
                    if type(v)is list:return [transform(x)for x in v]
                    if type(v)is not dict:return v
                    req(MARK not in v,"marker outside typed binary key")
                    out={}
                    for k,x in v.items():
                        if k in KEYS and type(x)is dict and set(x)=={MARK,"size"}:
                            h=x[MARK];size=x["size"];req(valid_sha(h)and type(size)is int and 0<=size<=MAX_BLOB,"bounded binary marker")
                            name="blobs/"+h;req(z.getinfo(name).file_size==size,"exact blob size")
                            b=z.read(name);req(sha(b)==h,"exact blob hash")
                            refs+=1;req(refs<=r["refs"],"declared reference cap");runblobs.add(h);usedblobs.add(h)
                            out[k]=base64.b64encode(b).decode()
                        else:out[k]=transform(x)
                    return out
                fd,tmp=tempfile.mkstemp(dir=outdir,prefix=".cohort-run-");staged.append((tmp,outdir/r["name"]))
                with os.fdopen(fd,"wb")as w,z.open(f"runs/{n}.index")as idx:
                    for _ in range(r["rows"]):
                        raw=idx.read(4);req(len(raw)==4,"complete row index");i=struct.unpack("<I",raw)[0];req(i<len(offsets),"valid row reference")
                        usedrows.add(i);off,size=offsets[i];cat.seek(off);l=canon(transform(json.loads(cat.read(size))))
                        rawbytes+=len(l);req(rawbytes<=r["raw_bytes"],"declared raw byte cap");rawsha.update(l);w.write(l)
                    req(not idx.read(1),"no extra row index bytes")
                req(rawbytes==r["raw_bytes"]and rawsha.hexdigest()==r["raw_sha256"]and refs==r["refs"]and len(runblobs)==r["unique_blobs"],"exact entire run SHA/inventory")
                allrefs+=refs
            req(len(usedrows)==meta["catalog_rows"]and len(usedblobs)==meta["unique_blobs"]and allrefs==meta["total_refs"],"complete cohort use inventory")
            req(set(names)=={"manifest.json","catalog.jsonl"}|{f"runs/{n}.index"for n in range(len(runs))}|{"blobs/"+h for h in usedblobs},"no unreferenced ZIP members")
            linked=[]
            try:
                for tmp,target in staged:os.link(tmp,target);linked.append(target)
            except BaseException:
                for f in linked:f.unlink()
                raise
        finally:
            for tmp,_ in staged:os.unlink(tmp)
    return meta
def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="action",required=True)
    packp=sub.add_parser("pack");packp.add_argument("dst",type=Path);packp.add_argument("raw",nargs="+",type=Path)
    up=sub.add_parser("unpack");up.add_argument("src",type=Path);up.add_argument("outdir",type=Path)
    a=p.parse_args();print(json.dumps(pack(a.raw,a.dst)if a.action=="pack"else unpack(a.src,a.outdir),sort_keys=True))
if __name__=="__main__":main()
