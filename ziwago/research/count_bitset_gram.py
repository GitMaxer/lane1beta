"""Research-only native count Gram directly from authenticated packed bitplanes."""
from __future__ import annotations
import numpy as np
import torch
_POP=np.asarray([int(i).bit_count() for i in range(256)],dtype=np.uint8)

def code_masks(archive,max_mask_bytes=8*1024*1024):
    if archive._digest()!=archive.archive_sha256:raise ValueError("archive binding mismatch")
    n,d=archive.shape;rowbytes=archive.group//8;stride=n*rowbytes;pos=0;groups=[]
    if max_mask_bytes<1 or sum(min((1<<w)-1,archive.denominator)*stride for w in archive.widths)>max_mask_bytes:raise ValueError("code mask budget exceeded")
    for width in archive.widths:
        if width>8:raise ValueError("direct code mask only for at most 8 bits")
        planes=[]
        for _ in range(width):
            p=np.frombuffer(archive.payload[pos:pos+stride],dtype=np.uint8).reshape(n,rowbytes);pos+=stride;planes.append(p)
        masks={}
        # Count zero contributes no dot product. Derive each nonzero code
        # directly from bitplane intersections, not a dense float rate matrix.
        for value in range(1,min(1<<width,archive.denominator+1)):
            a=np.full((n,rowbytes),255,dtype=np.uint8)
            for s,p in enumerate(planes):a &= p if value&(1<<s) else ~p
            if a.any():masks[value]=a
        groups.append(masks)
    if pos!=len(archive.payload):raise ValueError("archive size mismatch")
    return groups
def gram(left,right,*,pair_budget_bytes=4*1024*1024,gram_budget_bytes=64*1024*1024,mask_budget_bytes=16*1024*1024):
    if left.shape[1]!=right.shape[1] or left.group!=right.group or left.denominator!=right.denominator:raise ValueError("incompatible rate archives")
    nr,nc=left.shape[0],right.shape[0];rowbytes=left.group//8
    if type(pair_budget_bytes) is not int or pair_budget_bytes<1 or nr*nc*8>gram_budget_bytes:raise ValueError("Gram budget exceeded")
    # Account for intersection, lookup and reduced int/float temporaries.
    pair_bytes_per_pair=2*rowbytes+16
    if pair_budget_bytes<pair_bytes_per_pair:raise ValueError("pair budget too small")
    pairs=pair_budget_bytes//pair_bytes_per_pair
    cb=min(nc,max(1,int(pairs**.5)));rb=min(nr,max(1,pairs//cb))
    a=code_masks(left,mask_budget_bytes//2);b=code_masks(right,mask_budget_bytes//2);out=np.ones((nr,nc),np.float64)  # bias
    for lm,rm in zip(a,b,strict=True):
        for i,x in lm.items():
            f=float(np.float32(i)/np.float32(left.denominator))
            for j,y in rm.items():
                g=float(np.float32(j)/np.float32(right.denominator))
                for r in range(0,nr,rb):
                    for c in range(0,nc,cb):
                        hits=_POP[x[r:r+rb,None,:]&y[None,c:c+cb,:]].sum(-1,dtype=np.int64)
                        out[r:r+rb,c:c+cb]+=hits*(f*g)
    return torch.from_numpy(out),sum(v.nbytes for g in a+b for v in g.values())

def fit_bitset_dual(old_archive,new_archive,old_y,new_y,chunk=16,regularization=.1):
    if type(chunk) is not int or chunk<1 or regularization<=0 or len(old_y)!=old_archive.shape[0] or len(new_y)!=new_archive.shape[0] or old_y.shape[1]!=new_y.shape[1]:raise ValueError("invalid replay")
    n0=len(old_y);n1=len(new_y);d=old_archive.shape[1]+1
    if n0+n1>d:raise ValueError("dual requires n<=d")
    aa,m0=gram(old_archive,old_archive);ab,m1=gram(old_archive,new_archive);bb,m2=gram(new_archive,new_archive)
    k=torch.cat((torch.cat((aa,ab),1),torch.cat((ab.T,bb),1)),0)
    y=torch.cat((old_y,new_y)).double();alpha=torch.linalg.solve(k+regularization*torch.eye(len(y),dtype=torch.float64),y)
    w=torch.zeros(d,y.shape[1],dtype=torch.float64);peak=read=0
    for offset,archive in ((0,old_archive),(n0,new_archive)):
        for start in range(0,archive.shape[0],chunk):
            end=min(start+chunk,archive.shape[0]);x,b=archive.restore_slice(start,end,archive.source_sha256,archive.archive_sha256);read+=b
            z=torch.cat((x,torch.ones(len(x),1)),1).double();peak=max(peak,z.numel()*8);w+=z.T@alpha[offset+start:offset+end]
    return w.float(),dict(dual_gram_rhs_bytes=(k.numel()+alpha.numel())*8,peak_code_mask_bytes=max(m0,m1,m2),peak_design_chunk_bytes=peak,decoded_payload_bytes=read,gram_block_bytes=sum(v.numel()*8 for v in (aa,ab,bb)))
