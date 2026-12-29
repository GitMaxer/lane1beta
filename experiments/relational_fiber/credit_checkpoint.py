"""Atomic RFC12 composite checkpoint: RFC11 state plus sparse fiber batches.
Canonical schema, bounded payload, bank/revision/closed-world pin and no pickle.
"""
from pathlib import Path
from hashlib import sha256
import json
import os
import tempfile
from collections import deque
from connectome_checkpoint import (_json,_mapping,_list,_id,_int,_number,_unique_pairs,
                                   _bad_constant,_fail,checkpoint_bytes,restore_bytes,MAX_BYTES)
from geometric_credit import FiberMemory,HISTORY,MAX_ROWS,MAX_WORLDS,MAX_ROUTE

LIMIT=MAX_BYTES+4*1024*1024


def credit_bytes(learner,outcomes,fiber):
    if (fiber.pending is not None or fiber.bank_snapshot!=learner.bank.snapshot
            or fiber.worlds!=outcomes.worlds or len(fiber.worlds)!=learner.revision):
        raise ValueError("non-quiescent or mismatched composite state")
    base,_=checkpoint_bytes(learner,outcomes)
    payload=dict(version=1,bank=fiber.bank_snapshot,base=json.loads(base),
                 worlds=sorted(fiber.worlds),
                 batches=[[[list(k),list(v)] for k,v in sorted(batch.items())] for batch in fiber.batches])
    digest=sha256(_json(payload)).hexdigest()
    blob=_json(dict(payload=payload,sha256=digest))
    if len(blob)>LIMIT:raise ValueError("composite checkpoint size")
    return blob,digest


def _row(key,val,relations):
    key=_list(key,4+MAX_ROUTE);kind=key[0] if key else ""
    if kind=="link":
        _fail(len(key)==5 and key[1] in relations);[_int(x,4,-4) for x in key[2:]]
        count=5
    elif kind=="link_parent":
        _fail(len(key)==3 and key[1] in relations);_int(key[2],2,-2);count=5
    elif kind in ("route","trial","route_probe"):
        _fail(5<=len(key)<=4+MAX_ROUTE and all(r in relations for r in key[4:]))
        _int(key[1],4,-4);_int(key[2],0);_int(key[3],0)
        count=2+3*(len(key)-4) if kind=="route" else 1
    elif kind in ("compute","compute_action"):
        _fail(len(key)==5 and key[1] in relations)
        _int(key[2],2,-2);_int(key[3],4,-4);_int(key[4],3)
        count=2 if kind=="compute" else 1
    elif kind=="residual":
        _fail(len(key)==6 and key[1] in relations)
        _int(key[2],2,-2);_int(key[3],2,-2);_int(key[4],3);_int(key[5],1);count=2
    elif kind=="residual_parent":
        _fail(len(key)==4 and key[1] in relations)
        _int(key[2],3);_int(key[3],1);count=2
    elif kind=="compute_parent":
        _fail(len(key)==2 and key[1] in relations);count=2
    elif kind=="compute_global":
        _fail(len(key)==1);count=2
    else:raise ValueError("unknown fiber key")
    arr=_list(val,count,count)
    if kind.startswith("link"):
        vals=tuple(_number(x,0.,1. if i<3 else (4. if i==3 else 1e6)) for i,x in enumerate(arr))
        _fail(abs(vals[1]-vals[0]-vals[2])<1e-8)
    elif kind=="route" or kind.startswith("residual"):vals=tuple(_number(x,-1.,1.) for x in arr)
    else:vals=tuple(_number(x,0.,16. if i==1 else 1.) for i,x in enumerate(arr))
    return tuple(key),vals


def restore_credit(blob,learner_template,outcome_template,*,expected_digest=None,min_revision=0):
    _fail(type(blob) is bytes and len(blob)<=LIMIT,"composite byte bound")
    env=_mapping(json.loads(blob,object_pairs_hook=_unique_pairs,parse_constant=_bad_constant),("payload","sha256"))
    p=_mapping(env["payload"],("version","bank","base","worlds","batches"))
    digest=sha256(_json(p)).hexdigest()
    _fail(env["sha256"]==digest and (expected_digest is None or digest==expected_digest),"composite digest")
    _fail(type(p["version"]) is int and p["version"]==1 and p["bank"]==learner_template.bank.snapshot,"composite bank/version")
    L,M,_=restore_bytes(_json(p["base"]),learner_template,outcome_template,min_revision=min_revision)
    worlds=[_id(w) for w in _list(p["worlds"],MAX_WORLDS)]
    _fail(len(set(worlds))==len(worlds)==L.revision and set(worlds)==M.worlds,"composite world mismatch")
    f=FiberMemory(p["bank"]);f.worlds=set(worlds)
    relations=set(L.bank.relations)
    for batch in _list(p["batches"],HISTORY,min(HISTORY,len(worlds))):
        out={}
        for pair in _list(batch,MAX_ROWS):
            k,v=_row(*_list(pair,2,2),relations)
            _fail(k not in out,"duplicate fiber address");out[k]=v
        f.batches.append(out)
    return L,M,f,digest


def save_credit(path,L,M,f):
    blob,digest=credit_bytes(L,M,f);path=Path(path);tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as handle:
            tmp=Path(handle.name);handle.write(blob);handle.flush();os.fsync(handle.fileno())
        os.replace(tmp,path)
        if os.name=="posix":
            fd=os.open(path.parent,os.O_RDONLY)
            try:os.fsync(fd)
            finally:os.close(fd)
    finally:
        if tmp is not None and tmp.exists():tmp.unlink()
    return digest,len(blob)
