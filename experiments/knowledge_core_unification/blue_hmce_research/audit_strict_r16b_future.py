"""Read-only replay of strict R16b against original pinned R15 trained archive.
Requires the two exact joined historical gzip files (not generated here).
No native owner, no training or fitted model changes. Output stdout only.
"""
import argparse,collections,gzip,hashlib,json
from pathlib import Path
import numpy as np
from adaptive_family_geometry import lib
from compile_frozen_monomials import FAMILIES,decision
from precomputed_sparse_guard import PrecompiledBank
from precomputed_sparse_guard_strict import StrictPrecompiledBank

EXPECTED={
    "r15_primary":"788251cbe4789a08283883d0e29a5ad9ca6a0e5d8b92361758affd71b0dd5f9f",
    "r15_reserve":"981d5ee208c527e69b83f424d54dc9553762daa2a454d3eebc9c8565f0a66db5",
}
def check(v,msg):
    if not v:raise RuntimeError(msg)
def file_sha(p):
    h=hashlib.sha256()
    with p.open("rb")as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()
def run(archives,dirs,r16):
    counts=collections.Counter()
    max_error=0.
    with gzip.open(r16,"rt")as receipts:
        for archive,sd in zip(archives,dirs,strict=True):
            check(file_sha(archive)==EXPECTED[sd.name],"exact original R15 archive")
            sources={}
            for f in sd.glob("*_sources.json"):
                seed,world=f.stem.split("_",1)
                sources[int(seed),world.removesuffix("_sources")]={r["id"]:r for r in json.loads(f.read_text())}
            frozen={}
            with gzip.open(archive,"rt")as stream:
                for line in stream:
                    r=json.loads(line);key=(r["seed"],r["world"],tuple(r["order"]));kind=r["kind"]
                    if kind=="cal_family" and r["mode"] in FAMILIES:
                        old=json.loads(next(receipts))
                        check(old["kind"]=="compiled_plan" and old["mode"]==r["mode"] and old["archive"]==sd.name,"exact original model receipt order")
                        mat=np.array(r["matrix"],dtype=np.float64)
                        check(hashlib.sha256(mat.tobytes()).hexdigest()==old["matrix_sha"],"actual original learned matrix bytes")
                        frozen[key+(r["phase"],r["mode"])]=([(StrictPrecompiledBank(m),PrecompiledBank(m)) for m in mat],r["gate"].get("selected"),r["missing_gate"].get("selected"))
                        counts["plans"]+=1
                    if kind!="held_after_gates":continue
                    for ph in (0,1):
                        for mode in FAMILIES:
                            banks,t,tm=frozen[key+(ph,mode)]
                            for missing,rows in enumerate(r["predictions"][str(ph)][mode]):
                                selected=tm if missing else t
                                threshold=selected["threshold"] if selected else None
                                for p in rows:
                                    old=json.loads(next(receipts))
                                    check(old["archive"]==sd.name and old["source"]==p["id"] and old["mode"]==mode and old["phase"]==ph and old["missing"]==bool(missing),"exact source cohort and order")
                                    raw=sources[key[:2]][p["id"]]["first"]
                                    if missing:raw="Unknown file: "+raw.split(" file: ",1)[1]
                                    x,ctx=lib(raw)
                                    counts["source_reads"]+=1
                                    if ctx is None and len(banks)>1:
                                        check(old["kind"]=="source_abstain" and p["prediction"] is None and not p["authorized"],"typed missing context abstention")
                                        counts["missing_context_abstain"]+=1;continue
                                    b,d=banks[0 if len(banks)==1 else ctx]
                                    row=d.plan.values(*d.plan.primitives(raw))
                                    check(np.array_equal(row[list(d.plan.indices)],x[list(d.plan.indices)]),"exact active features")
                                    ref=np.asarray(p["prediction"],dtype=np.float64)
                                    check(hashlib.sha256(ref.tobytes()).hexdigest()==old["reference_sha"],"exact frozen actual reference")
                                    yd,_,_=d.evaluate(row,threshold)
                                    y,fb,_=b.evaluate(row,threshold)
                                    check(y is not None and decision(y,threshold)==decision(ref,threshold)==decision(yd,threshold),"strict decision exact")
                                    check(decision(y,threshold)[1]==p["authorized"],"strict frozen authorization")
                                    check(bool(np.min(np.abs(y))>=1e-8)==bool(np.min(np.abs(ref))>=1e-8),"strict margin exact")
                                    check(np.all(np.abs(y-ref)<=b.bound),"strict per-row numerical bound")
                                    if fb:check(y.tobytes()==(b.matrix@row).tobytes(),"exact dense fallback")
                                    counts["scored"]+=1;counts["fallback"]+=int(fb);counts["authorized"]+=int(p["authorized"]);counts["raw_exact"]+=int(y.tobytes()==ref.tobytes())
                                    max_error=max(max_error,float(np.max(np.abs(y-ref))))
            # Only two independent archive sets, no shared model state.
        check(not receipts.readline(),"complete exact source/plan inventory")
    check(counts["plans"]==288 and counts["source_reads"]==55296 and counts["scored"]==46080 and counts["authorized"]==12796,"complete original frozen cohort")
    return dict(counts=dict(counts),max_error=max_error,scope="strict companion replay of original exact R15 trained and R16 reference receipts; no native, no output authority")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--archives",nargs=2,type=Path,required=True)
    p.add_argument("--source-dirs",nargs=2,type=Path,required=True)
    p.add_argument("--r16",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a.archives,a.source_dirs,a.r16),sort_keys=True,allow_nan=False))
