"""Normalization parity across supported coincidence arithmetic only."""
import torch
from ziwago.cognition.language import scalable_events as se
from ziwago.cognition.language.role_product import _product
from ..purple_vsa2_population_adjoint_p189.correction import population_cotangent

def corrected_encode(loop,*args,**kwargs):
    z,fresh=se.encode(loop,*args,**kwargs);p=z[:,384:512];norm=p.norm(dim=1,keepdim=True);out=z.clone();out[:,384:512]=torch.where(norm>1e-6,p/norm.clamp_min(1e-20),p);return out,fresh

def corrected_local(loop,frames,previous,onset,credit):
    if loop.architecture_id in (loop.ROLE_PRODUCT,loop.SCENE) and onset:raw=_product(loop.last_features[:64],loop.role_basis)
    else:raw=loop.last_mesh_vector_bins.mean(0)@loop.temporal_encoder
    g=credit.clone();g[384:512]=population_cotangent(raw,g[384:512]);return se.local_credit(loop,frames,previous,onset,g)
