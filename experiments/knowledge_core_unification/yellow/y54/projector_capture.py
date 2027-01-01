"""Bounded full-W-only capture; never broaden generic observer cap."""
import hashlib,base64
import numpy as np
def pack_chunk(x,left,right):
    a=x.detach().cpu().contiguous().numpy()
    if type(left)is not int or type(right)is not int or not 0<=left<right<=50257 or right-left>4096 or a.shape!=(516,right-left)or a.dtype!=np.float32 or not np.isfinite(a).all():
        raise ValueError("bounded exact current native projector chunk")
    b=a.tobytes()
    if len(b)>16*1024**2:raise ValueError("bounded chunk bytes")
    return dict(shape=list(a.shape),dtype=str(a.dtype),sha256=hashlib.sha256(b).hexdigest(),b64=base64.b64encode(b).decode())
