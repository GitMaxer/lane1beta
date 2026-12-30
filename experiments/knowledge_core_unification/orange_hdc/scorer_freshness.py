"""Finite, exact-frame detached comparison of old vs fresh score correction."""
import torch
import math

def certificate(stale, delta, slack=1e-10):
    if stale.dtype!=torch.float64 or delta.dtype!=torch.float64 or stale.ndim!=1 or stale.shape!=delta.shape or len(stale)<2 or not torch.isfinite(stale).all() or not torch.isfinite(delta).all() or not 0<slack<1:
        raise ValueError("invalid score comparison")
    top=stale.topk(2).values
    gap=float(top[0]-top[1]); width=float(delta.max()-delta.min())
    tol=slack*max(1.,float(stale.abs().max()),float(delta.abs().max()))
    bound=width+tol
    if not all(map(math.isfinite,(gap,width,tol,bound))) or not torch.isfinite(stale+delta).all():
        raise ValueError("nonfinite score arithmetic")
    return dict(gap=gap,range=width,slack=tol,certified=gap>bound)

def pack_delta(v,bits=4,block=32):
    if v.ndim!=1 or v.dtype!=torch.float64 or not len(v) or not torch.isfinite(v).all() or bits not in (4,8) or block<1:
        raise ValueError("invalid delta")
    qmax=2**(bits-1)-1; scales=[]; qs=[]
    for z in v.split(block):
        scale=float(z.abs().max())/qmax
        scales.append(scale)
        qs.extend(torch.round(z/scale).clamp(-qmax,qmax).to(torch.int64).tolist() if scale else [0]*len(z))
    raw=bytes((a&255) for a in qs) if bits==8 else bytes((qs[i]&15)|((qs[i+1]&15)<<4 if i+1<len(qs) else 0) for i in range(0,len(qs),2))
    return raw,torch.tensor(scales,dtype=torch.float64),len(v),bits,block

def unpack_delta(p):
    raw,scales,n,bits,block=p
    if bits not in (4,8) or n<1 or block<1 or len(raw)!=(n if bits==8 else (n+1)//2) or scales.shape!=((n+block-1)//block,) or not torch.isfinite(scales).all() or (scales<0).any():
        raise ValueError("invalid packed delta")
    if bits==4 and n%2 and raw[-1]>>4:raise ValueError("invalid nibble padding")
    ints=list(raw) if bits==8 else [i for b in raw for i in (b&15,b>>4)]
    q=torch.tensor([i if i<2**(bits-1) else i-2**bits for i in ints[:n]],dtype=torch.float64)
    if (q.abs()>2**(bits-1)-1).any():raise ValueError("reserved signed value")
    out=q*scales.repeat_interleave(block)[:n]
    if not torch.isfinite(out).all():raise ValueError("nonfinite decoded delta")
    return out

def mixed_delta(v,wmax,budget,block=32):
    """Minimum greedy upgrade schedule; actual quantization error, no target IDs."""
    if not isinstance(wmax,(float,int)) or not isinstance(budget,(float,int)) or not 0<wmax<float('inf') or not 0<=budget<float('inf'):
        raise ValueError("invalid bit budget")
    blocks=list(v.split(block));variants=[];errors=[];cost=[]
    for b in blocks:
        ps=[pack_delta(b,k,block)for k in (4,8)]
        variants.append(ps);errors.append([float((unpack_delta(p)-b).square().sum())for p in ps])
        cost.append(len(ps[1][0])-len(ps[0][0]))
    bits=[0]*len(blocks)
    def bound():return 2*wmax*sum(errors[i][k]for i,k in enumerate(bits))**.5
    order=sorted(range(len(bits)),key=lambda i:(-(errors[i][0]-errors[i][1])/max(1,cost[i]),i))
    for i in order:
        if bound()+1e-10<budget:break
        if errors[i][1]<errors[i][0]:bits[i]=1
    packed=[variants[i][k] for i,k in enumerate(bits)]
    q=torch.cat([unpack_delta(p)for p in packed])
    # Bit field physically packed; independent block decoder uses 4/8 from bit field.
    bitfield=bytes(sum(bits[j]<<(j-i) for j in range(i,min(i+8,len(bits))))for i in range(0,len(bits),8))
    raw=b''.join(p[0]for p in packed);scales=torch.cat([p[1]for p in packed])
    offset=0;decoded=[]
    for i,b in enumerate(blocks):
        k=8 if (bitfield[i//8]>>(i%8))&1 else 4
        size=len(b) if k==8 else (len(b)+1)//2
        decoded.append(unpack_delta((raw[offset:offset+size],scales[i:i+1],len(b),k,block)));offset+=size
    if offset!=len(raw) or not torch.equal(q,torch.cat(decoded)):raise ValueError("mixed exact decoding")
    return q,dict(payload=len(raw)+scales.numel()*8+len(bitfield)+12,bits=[4+4*k for k in bits],bound=bound(),budget=budget,budget_pass=bound()+1e-10<budget)
