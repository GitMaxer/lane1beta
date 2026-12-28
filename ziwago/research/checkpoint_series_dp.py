"""Research-only offline exact keyframe schedule optimization under bounded depth.

All source frames already exist. Dynamic programming minimizes complete encoded
record bytes for key vs adjacent delta choices; nothing predicts future native
events or changes the live clock. Same authenticated series reader.
"""
from __future__ import annotations
import json,zlib
from .checkpoint_series import HEADER,MAGIC,sha,xor,shuffle4,modular_delta,resize_reference
def encode_json(v):return json.dumps(v,separators=(",",":"),sort_keys=True,allow_nan=False).encode()
def _record(frame,mode,payload,depth):
    return dict(mode=mode,raw_bytes=len(frame),payload_bytes=len(payload),sha256=sha(frame),depth=depth)
def optimize_series(frames,*,max_depth=3,advanced_transforms=False,variable_delta=False,max_frames=1024,max_input_bytes=64*1024*1024,max_series_bytes=64*1024*1024):
    if (type(max_depth) is not int or not 0<=max_depth<=32 or not isinstance(frames,(tuple,list)) or not 1<=len(frames)<=max_frames
        or any(type(x) is not bytes or not x for x in frames) or sum(map(len,frames))>max_input_bytes):
        raise ValueError("offline source checkpoint budget")
    candidates=[];dp={0:(0,None,None)};history=[]
    for i,frame in enumerate(frames):
        keys=[("key",zlib.compress(frame))]
        if advanced_transforms:keys.append(("key_shuffle",zlib.compress(shuffle4(frame))))
        deltas=[]
        if i and (len(frame)==len(frames[i-1]) or variable_delta):
            old=frames[i-1];resize=len(frame)!=len(old);ref=resize_reference(old,len(frame)) if resize else old;tag="_resize" if resize else ""
            v=xor(frame,ref);deltas.append(("xor"+tag,zlib.compress(v)))
            if advanced_transforms:
                residual=modular_delta(frame,ref)
                deltas.extend((("xor"+tag+"_shuffle",zlib.compress(shuffle4(v))),("sub"+tag,zlib.compress(residual)),("sub"+tag+"_shuffle",zlib.compress(shuffle4(residual)))))
        candidates.append((keys,deltas));nextdp={}
        for d,(cost,_,_) in dp.items():
            for newd,choices in ((0,keys),(d+1,deltas if i and d<max_depth else [])):
                for j,(mode,payload) in enumerate(choices):
                    r=_record(frame,mode,payload,newd);score=cost+len(encode_json(r))+len(payload)
                    value=(score,d,j)
                    if newd not in nextdp or value<nextdp[newd]:nextdp[newd]=value
        if not nextdp:raise RuntimeError("offline schedule infeasible")
        history.append(nextdp);dp=nextdp
    depth=min(dp,key=lambda d:(dp[d][0],d));records=[];payload=[]
    for i in reversed(range(len(frames))):
        _,prior,j=history[i][depth];mode,p=candidates[i][0 if depth==0 else 1][j]
        records.append(_record(frames[i],mode,p,depth));payload.append(p);depth=prior
    records.reverse();payload.reverse();meta=encode_json(dict(max_depth=max_depth,records=records))
    size=HEADER.size+len(meta)+sum(map(len,payload))
    if size>max_series_bytes:raise ValueError("optimized series total budget")
    return HEADER.pack(MAGIC,len(meta))+meta+b"".join(payload),dict(frames=len(records),total_bytes=size,payload_bytes=sum(map(len,payload)),delta_frames=sum(not x["mode"].startswith("key") for x in records),max_depth=max(x["depth"] for x in records))
