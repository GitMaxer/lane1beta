"""Research device-neutral stateless background stream. Integer 32-bit
permutation keyed by semantic owner/zone/clock, independent of CPU/CUDA RNG
algorithms. Exact top-24-bit conversion to FP32 uniform. Not cryptographic;
qualification needed for long-run correlations and native training.
"""
from __future__ import annotations
import torch
from ziwago.core.local_rng import derive_noise_seed
MASK=0xffffffff
MIX=0x45d9f3b

def uniform(shape,seed,zone,tick,device='cpu'):
 n=1
 for s in shape:n*=int(s)
 if n<0 or n>2**32:raise ValueError('bounded counter range')
 key=derive_noise_seed(int(seed),'AGN5-portable-background-v1',str(zone),str(tick));key32=((key>>32)^key)&MASK
 x=(torch.arange(n,dtype=torch.int64,device=device)+key32)&MASK
 # Multiplication stays <2**63, so no signed-overflow semantics dependency.
 x=((x^(x>>16))*MIX)&MASK;x=((x^(x>>16))*MIX)&MASK;x=(x^(x>>16))&MASK
 return ((x>>8).to(torch.float32)*(2.**-24)).reshape(shape)

def sample(rate,seed,zone,tick):
 return (uniform(rate.shape,seed,zone,tick,rate.device)<rate).to(rate.dtype)
