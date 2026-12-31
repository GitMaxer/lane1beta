"""Independent exact binary parsing and actual archived native numeric rows."""
import argparse,base64,hashlib,importlib.util,io,json,struct
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[1]/"y24"/"audit.py"
s=importlib.util.spec_from_file_location("y50_q8_ref",P);q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
def sha(x):return hashlib.sha256(x).digest()
def arr(r):
    raw=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==r["sha256"]
    return np.frombuffer(raw,np.float32).reshape(r["shape"]).copy()
def independent(blob):
    f=io.BytesIO(blob);assert f.read(5)==b"Y50P1"
    n,na,npal=struct.unpack("<HHH",f.read(6));palette=struct.unpack("<"+"I"*npal,f.read(4*npal))
    def vector():
        kind=f.read(1)[0]
        if kind==1:return np.frombuffer(f.read(256),dtype="<f4").copy()
        assert kind==0
        raw=f.read(96);bits=int.from_bytes(f.read(5),"little")
        raw+=b"".join(struct.pack("<I",0x80000000 if bits&(1<<i)else 0)for i in range(40))
        return np.frombuffer(raw,dtype="<f4").copy()
    anchor=[]
    for _ in range(na):
        size=struct.unpack("<H",f.read(2))[0];rawkey=f.read(size);key=tuple(json.loads(rawkey));kh=f.read(32);ah=f.read(32);v=vector()
        assert sha(rawkey)==kh and sha(v.tobytes())==ah
        anchor.append((key,v))
    rows=[]
    for _ in range(n):
        idx,axis,nf,count=struct.unpack("<HBBH",f.read(6));ph=f.read(32);dh=f.read(32);key,a=anchor[idx]
        if nf==255:p=np.frombuffer(f.read(256),dtype="<f4").copy()
        else:
            p=vector()if axis==255 else q.action(a,axis)
            for _ in range(nf):
                fac=struct.unpack("<f",f.read(4))[0]
                # Independent scalar float32 division instead of vector operator.
                p=np.array([np.float32(float(v)/fac)for v in p],dtype=np.float32)
        d=bytearray(8192);prev=-1
        for _ in range(count):
            i,v=struct.unpack("<HB"if npal<=256 else "<HH",f.read(3 if npal<=256 else 4));assert prev<i<2048 and v<npal;prev=i
            struct.pack_into("<I",d,4*i,palette[v])
        assert sha(p.tobytes())==ph and sha(d)==dh
        rows.append((key,p,np.frombuffer(d,np.float32).copy()))
    assert not f.read(1)
    return rows
def audit(path,root,ref):
    H=hashlib.sha256();keys={};truth={}
    for l in path.open("rb"):
        H.update(l);d=json.loads(l)
        if d["stage"]=="relation_cleanup"and d["source_proposal"]and d["event_leaf"]["training"]:keys[d["source"]]=tuple(d["event_leaf"]["stable_key"])
        elif d["stage"]=="ca3_write":truth[d["selected"]]=(keys[d["key"]],arr(d["pole_after"]),arr(d["sdr_after"]))
    assert H.hexdigest()==ref["raw_sha256"]
    blob=(root/ref["output"]).read_bytes();assert hashlib.sha256(blob).hexdigest()==ref["payload_sha256"]
    res=independent(blob);assert len(res)==len(truth)
    for i,(k,p,s)in enumerate(res):
        a,b,c=truth[i];assert k==a and p.tobytes()==b.tobytes()and s.tobytes()==c.tobytes()
    # Numeric read arithmetic: same exact represented matrices => same
    # actual dot products; random query is detached not native.
    rng=np.random.default_rng(501);V=rng.normal(size=(64,50)).astype(np.float32)
    P=np.stack([r[1]for r in res]);T=np.stack([truth[i][1]for i in range(len(truth))])
    assert (P@V).tobytes()==(T@V).tobytes()
    return dict(raw=path.name,actual_rows=len(res),exact_row_numeric_bytes=len(res)*(64+2048)*4,exact_dot_products=len(res)*50)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--outdir",type=Path,required=True);a=p.parse_args()
    refs={v["raw"]:v for v in json.load((a.outdir/"summary.json").open())};rows=[audit(x,a.outdir,refs[x.name])for x in a.raw]
    assert len(rows)==len(refs)
    with (a.outdir/"audit.json").open("x")as f:json.dump(dict(status="INDEPENDENT_Y50_EXACT_NUMERIC_CODEC_PASS",rows=rows,execution_permitted=False),f,indent=2,sort_keys=True);f.write("\n")
if __name__=="__main__":main()
