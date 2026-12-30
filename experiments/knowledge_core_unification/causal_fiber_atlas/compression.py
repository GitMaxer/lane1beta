"""RFC25-S1: compact measured fibers with per-ray error certificates.

Post-hoc storage diagnostic only; not part of the preregistered primary gate.
No low-rank reconstruction is assumed to preserve a spiking event.
"""
import base64
import numpy as np
from fiber import D,BUDGET,EPS,PRED_MAX,PHASES,KEYS,MIX,Trace,Source,atlas,effect,need,fp,pin,rms,predict

COLS=2*D
def encode_bytes(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")

def decode_bytes(s,dtype,n):
    need(type(s) is str and type(n) is int and n>=0,"payload")
    b=base64.b64decode(s,validate=True)
    need(len(b)==n*np.dtype(dtype).itemsize,"payload length")
    return np.frombuffer(b,dtype=dtype)

def pack(C,condition):
    C=np.asarray(C,dtype=np.float64)
    need(C.ndim==2 and C.shape[1]==COLS and C.shape[0]>0 and C.shape[0]<65536 and np.isfinite(C).all(),"fiber geometry")
    n=len(C);idx=np.flatnonzero(np.any(C!=0,axis=1))
    # Exact common support; fall back to dense if indexing is not profitable.
    sparse=len(idx)*(2+2*COLS)<n*2*COLS
    values=C[idx] if sparse else C
    scale=np.max(np.abs(values),axis=0)/32767 if len(values) else np.zeros(COLS)
    scale=np.where(scale>0,scale,1.)
    q=np.round(values/scale).clip(-32767,32767).astype("<i2")
    payload={"schema":"rfc25-sparse-i16.v1","condition":condition,"matrix_pin":fp(C),"n":n,
             "row_count":len(values),"sparse":bool(sparse),"rows":encode_bytes(idx.astype("<u2")) if sparse else "",
             "coefficients":encode_bytes(q),"scale":scale.tolist()}
    reconstructed=np.zeros_like(C)
    if sparse:reconstructed[idx]=q.astype(float)*scale
    else:reconstructed=q.astype(float)*scale
    errs=np.sqrt(np.mean((C-reconstructed)**2,axis=0))
    # The per-column certificate is computed against actual measured columns;
    # nextafter conservatively rounds the represented bounds upward.
    payload["ray_error"]=np.nextafter(errs,np.inf).tolist()
    payload["digest"]=pin(payload)
    return payload

def unpack(record,condition):
    need(record["digest"]==pin({k:v for k,v in record.items() if k!="digest"}) and
         record["schema"]=="rfc25-sparse-i16.v1" and record["condition"]==condition,"exact condition/payload")
    n=record["n"];m=record["row_count"];s=record["sparse"]
    need(type(n) is int and 0<n<65536 and type(m) is int and 0<=m<=n and type(s) is bool,"dimensions")
    scale=np.asarray(record["scale"],dtype=float);error=np.asarray(record["ray_error"],dtype=float)
    need(scale.shape==error.shape==(COLS,) and np.all(scale>0) and np.all(error>=0) and
         np.isfinite(scale).all() and np.isfinite(error).all(),"quantization bounds")
    q=decode_bytes(record["coefficients"],"<i2",m*COLS).reshape(m,COLS)
    need(np.all(q!=-32768),"signed quantization range")
    C=np.zeros((n,COLS))
    if s:
        rows=decode_bytes(record["rows"],"<u2",m).astype(int)
        need(np.all(rows<n) and np.all(np.diff(rows)>0),"strict sparse row support")
        C[rows]=q.astype(float)*scale
    else:
        need(m==n and record["rows"]=="","dense geometry")
        C=q.astype(float)*scale
    need(np.isfinite(C).all(),"finite decode")
    return C,error

def validate(record,C,condition):
    got,err=unpack(record,condition);C=np.asarray(C,dtype=float)
    need(C.shape==got.shape and fp(C)==record["matrix_pin"],"original physical dictionary")
    measured=np.sqrt(np.mean((C-got)**2,axis=0))
    need(np.all(measured<=err),"measured per-ray error certificate")
    return got,err

def upper_relative(got,err,u,target):
    """Triangle bound for the *finite measured model*, not true dynamics."""
    target=np.asarray(target,dtype=float);u=np.asarray(u,dtype=float)
    need(u.shape==(D,) and np.sum(np.abs(u))<=BUDGET+1e-10,"bounded mixture")
    n=rms(target)
    if n<=EPS:return None
    alpha=np.abs(u)/BUDGET
    cost=float(alpha@err[2*np.arange(D)+(u>=0).astype(int)])
    return (rms(predict(got,u)-target)+cost)/n

def storage_diagnostic(raw,verified):
    """Audit stored coordinates; no gate or plan changed from primary run."""
    results=[]
    for case,row in zip(raw["cases"],verified["rows"],strict=True):
        src=Source.decode(case["source"]);d={k:Trace.decode(t) for k,t in case["arms"].items()}
        z=d["off"]
        charts=atlas(z,{(p,i,s):d[f"probe:{p}:{i}:{s}"] for p in PHASES for i,s in KEYS},
                       {p:d[f"mix:{p}"] for p in PHASES})
        for p,c in charts.items():
            cond={"witness":src.witness,"seed":z.owner,"root":z.root,"anchor":z.anchor,
                  "phase":p,"pre_state":c["pre_state"]}
            C=c["C"];record=pack(C,cond);got,err=validate(record,C,cond)
            tests=[]
            for role,r in row["roles"].items():
                a=r["plans"]["local"]
                if a["phase"]!=p:continue
                target=effect(z,d["reference:"+role]);u=np.asarray(a["u"])
                bound=upper_relative(got,err,u,target)
                actual=rms(predict(C,u)-target)/rms(target) if rms(target)>EPS else None
                if bound is not None:need(actual<=bound+1e-12,"sound bounded-model certificate")
                tests.append({"role":role,"original_pred_relative":actual,"compressed_upper_relative":bound,
                              "primary_permit":a["permit"],
                              "model_permit_retained":bool(a["permit"] and bound is not None and bound<=PRED_MAX)})
            binary=(2*record["row_count"]*COLS+ (2*record["row_count"] if record["sparse"] else 0)+16*COLS)
            import json
            total=len(json.dumps(record,separators=(",",":")).encode())
            results.append({"seed":z.owner,"source":src.source_id,"phase":p,"validation":c["validated"],
                            "n":len(C),"nonzero_rows":int(np.count_nonzero(np.any(C!=0,axis=1))),
                            "dense_f64_bytes":int(C.nbytes),"dense_f32_bytes":int(C.size*4),
                            "binary_bytes":binary,"json_bytes":total,"max_ray_error":float(max(err)),
                            "tests":tests,"packed":record})
    return {"scope":"post-hoc compact finite dictionary, no physical reachability guarantee from compression alone",
            "results":results,"runtime_promotion":False}

def consolidated_cells(primary,storage):
    """Research-only immutable chart index, exactly scoped by source and owner.

    A source is admitted only by the primary independent-owners ledger. A
    compact cell for each role must additionally preserve the finite-model
    permission; missing/uncertain cells are not replaced with pooled geometry.
    Never returns runtime authority, even for mathematical positive controls.
    """
    cells={}
    for sid,decision in primary["ledger"].items():
        if not decision["admitted"]:continue
        ledger=decision["shadow"];need(ledger["runtime_authority"] is False,"shadow authority")
        eligible=[r for r in primary["rows"] if r["source_id"]==sid and r["pair_gate"] and
                  r["receipt"] in ledger["evidence"] and r["root"] in ledger["owners"] and r["seed"] in ledger["seeds"]]
        need(len({r["root"] for r in eligible})>=2,"independent source cells")
        staged={}
        for r in eligible:
            selected=[]
            for role,d in r["roles"].items():
                p=d["plans"]["local"]["phase"]
                cond={"witness":r["witness"],"seed":r["seed"],"root":r["root"],"anchor":r["anchor"],
                      "phase":p,"pre_state":r["charts"][str(p)]["pre_state"]}
                matches=[x for x in storage["results"] if x["packed"]["condition"]==cond]
                need(len(matches)==1,"qualified condition lookup");x=matches[0]
                unpack(x["packed"],cond)
                results=[t for t in x["tests"] if t["role"]==role]
                need(len(results)==1,"qualified role lookup")
                if (not x["validation"] or not results[0]["model_permit_retained"] or
                    not d["plans"]["local"]["permit"] or results[0]["compressed_upper_relative"] is None or
                    results[0]["compressed_upper_relative"]>PRED_MAX):break
                selected.append({"role":role,"condition":cond,"packed":x["packed"],"u":d["plans"]["local"]["u"],
                                 "upper_relative":results[0]["compressed_upper_relative"],"physical_receipt":r["receipt"]})
            if len(selected)==2:
                key=pin({"witness":r["witness"],"root":r["root"],"anchor":r["anchor"]})
                need(key not in cells and key not in staged,"unique owner/source cell")
                staged[key]={"source":sid,"roles":selected,"runtime_authority":False}
        if len(staged)>=2:cells.update(staged)
    return {"scope":"read-only state-bound accepted compact research cells","cells":cells,"runtime_authority":False}
