"""Research-only chunked native rate replay into exact normal equations."""
from __future__ import annotations
import torch

def fit_count_stream(archive,old_y,new_x,new_y,chunk,regularization=.1):
    if type(chunk) is not int or chunk<1 or regularization<=0 or old_y.ndim!=2 or len(old_y)!=archive.shape[0] or new_x.ndim!=2 or new_x.shape[1]!=archive.shape[1] or new_y.shape!=(len(new_x),old_y.shape[1]) or any(not torch.isfinite(v).all() for v in (old_y,new_x,new_y)):
        raise ValueError("invalid streamed replay")
    d=archive.shape[1]+1;g=torch.zeros(d,d,dtype=torch.float64);h=torch.zeros(d,old_y.shape[1],dtype=torch.float64);read=0;peak=0;chunks=0
    def update(x,y):
        nonlocal g,h,peak,chunks
        a=torch.cat((x,torch.ones(len(x),1)),dim=1).double()
        g+=a.T@a;h+=a.T@y.double();peak=max(peak,a.numel()*8);chunks+=1
    for start in range(0,len(old_y),chunk):
        end=min(start+chunk,len(old_y));x,n=archive.restore_slice(start,end,archive.source_sha256,archive.archive_sha256);read+=n;update(x,old_y[start:end])
    for start in range(0,len(new_x),chunk):update(new_x[start:start+chunk],new_y[start:start+chunk])
    w=torch.linalg.solve(g+regularization*torch.eye(d,dtype=torch.float64),h).float()
    return w,dict(chunks=chunks,decoded_payload_bytes=read,peak_design_chunk_bytes=peak,normal_equation_bytes=(g.numel()+h.numel())*8)
