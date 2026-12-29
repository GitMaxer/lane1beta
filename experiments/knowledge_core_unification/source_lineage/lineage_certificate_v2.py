"""Detached source-lineage evidence schema v2, no authority or runtime writes."""
from hashlib import sha256
import json
import math

SCHEMA="lineage-receipt-v2"
FIELDS={"status","identity","occurrences","proof","candidates","geometry","direction","execution_permitted"}
MAX_ROWS=64
MAX_REFS=64
MAX_CANDIDATES=8
SCORE_ATOL=2e-7  # FP32 candidate kernel diagnostic only; not admission
DIRECTION_ATOL=1e-14  # FP64 anchor diagnostic only; not admission

def canonical(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
def digest(x):
    return sha256(canonical(x)).hexdigest()
def check(ok,reason):
    if not ok:raise ValueError(reason)
def seq(x,cap):
    check(type(x) in (tuple,list) and len(x)<=cap,"sequence bound")
    return x
def name(x):
    check(type(x) is str and 0<len(x)<=256,"identity")
    return x
def numeric(x):
    check(type(x) is float and math.isfinite(x),"finite float")
    return x
def integer(x):
    check(type(x) is int and abs(x)<2**63,"bounded integer")
    return x
def _pieces(answer):
    """Preserve exact structural order, all floats as lossless IEEE hex."""
    check(type(answer) is dict and set(answer)==FIELDS,"answer schema")
    check(answer["execution_permitted"] is False,"no execution authority")
    ident=answer["identity"]
    if ident is not None:name(ident)
    occ=[name(x) for x in seq(answer["occurrences"],MAX_ROWS)]
    proof=[]
    for o,refs in seq(answer["proof"],MAX_ROWS):
        proof.append([name(o),[[name(g),name(w),integer(r),name(e)]
                              for g,w,r,e in seq(refs,MAX_REFS)]])
    candidates=[];scores=[]
    for i,v in seq(answer["candidates"],MAX_CANDIDATES):
        candidates.append(name(i));v=numeric(v)
        check(-1<=v<=1,"score range")
        scores.append(v.hex())
    check(len(candidates)==len(set(candidates)),"duplicate candidate")
    geom=[]
    for o,facets in seq(answer["geometry"],MAX_ROWS):
        geom.append([name(o),[[name(a),name(b),integer(k)] for a,b,k in seq(facets,120)]])
    d=seq(answer["direction"],64)
    check(len(d) in (0,64),"direction shape")
    d=[numeric(x).hex() for x in d]
    exact=dict(status=name(answer["status"]),identity=ident,occurrences=occ,proof=proof,
               candidate_ids=candidates,geometry=geom,direction_dim=len(d),execution_permitted=False)
    raw=dict(scores=scores,direction=d)
    return exact,raw

def split(answer):
    exact,raw=_pieces(answer)
    out=dict(schema=SCHEMA,structural=exact,numeric=raw,structural_sha256=digest(exact),
             numeric_sha256=digest(raw),legacy_answer_sha256=digest(answer))
    reconstruct(out)
    return out

def reconstruct(record):
    check(type(record) is dict and set(record)=={"schema","structural","numeric","structural_sha256","numeric_sha256","legacy_answer_sha256"},"receipt schema")
    check(record["schema"]==SCHEMA,"schema version")
    s,n=record["structural"],record["numeric"]
    check(type(s) is dict and set(s)=={"status","identity","occurrences","proof","candidate_ids","geometry","direction_dim","execution_permitted"},"structure schema")
    check(type(n) is dict and set(n)=={"scores","direction"},"numeric schema")
    check(record["structural_sha256"]==digest(s) and record["numeric_sha256"]==digest(n),"receipt hash")
    ids=seq(s["candidate_ids"],MAX_CANDIDATES);scores=seq(n["scores"],MAX_CANDIDATES)
    check(len(ids)==len(scores),"candidate count")
    def unhex(x):
        check(type(x) is str and len(x)<=32,"float hex bound")
        z=numeric(float.fromhex(x))
        check(z.hex()==x,"noncanonical float hex")
        return z
    out=dict(status=s["status"],identity=s["identity"],occurrences=s["occurrences"],
             proof=s["proof"],candidates=[[i,unhex(v)]for i,v in zip(ids,scores,strict=True)],
             geometry=s["geometry"],direction=[unhex(v)for v in seq(n["direction"],64)],execution_permitted=s["execution_permitted"])
    expected_s,expected_n=_pieces(out)
    check(s==expected_s and n==expected_n,"receipt field validation")
    check(record["legacy_answer_sha256"]==digest(out),"legacy answer hash")
    return out

def diagnostic_compare(left,right):
    """Compare two complete received records; tolerance is not qualification."""
    a,b=reconstruct(left),reconstruct(right)
    structural=left["structural"]==right["structural"]
    if not structural:
        return dict(structural_equal=False,numeric_exact=False,within_diagnostic_bound=False,max_score_delta=None,max_direction_delta=None)
    def delta(x,y):
        return max((abs(i-j)for i,j in zip(x,y,strict=True)),default=0.)
    d1=delta([x[1]for x in a["candidates"]],[x[1]for x in b["candidates"]])
    d2=delta(a["direction"],b["direction"])
    return dict(structural_equal=True,numeric_exact=left["numeric"]==right["numeric"],
                within_diagnostic_bound=d1<=SCORE_ATOL and d2<=DIRECTION_ATOL,
                max_score_delta=d1,max_direction_delta=d2)
