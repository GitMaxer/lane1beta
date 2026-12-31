"""Local population normalization correction, experimental only."""
import torch
from ziwago.cognition.language import scalable_events as se

def encode_corrected(loop,*args,**kwargs):
    z,fresh=se.encode(loop,*args,**kwargs);p=z[:,384:512];norm=p.norm(dim=1,keepdim=True);out=z.clone();out[:,384:512]=torch.where(norm>1e-6,p/norm.clamp_min(1e-20),p);return out,fresh

def population_cotangent(raw,credit):
    norm=raw.norm()
    if float(norm)<=1e-6:return credit
    u=raw/norm;return (credit-u*(u@credit))/norm

def local_corrected(loop,frames,previous,onset,credit):
    # Native default only; raw projected block is from actual parent tick bins.
    raw=loop.last_mesh_vector_bins.mean(0)@loop.temporal_encoder;g=credit.clone();g[384:512]=population_cotangent(raw,g[384:512]);return se.local_credit(loop,frames,previous,onset,g)
