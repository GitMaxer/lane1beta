"""Receptive rank restricted to native dendritic-specialization blocks.
Block positions stay anchored to physical identities; control shuffles block
ownership at matched sizes. No change to native branch or cell assignments.
"""
from contextlib import contextmanager
import numpy as np
from receptor import receiver_pack
from receptive_transport import TransportMap,Mapped,physical_to_rank

def branch_groups(alpha):
    a=np.asarray(alpha,float)
    if a.ndim!=2 or a.shape[1]!=7 or not np.isfinite(a).all():raise ValueError('native branch specialization')
    return np.argmax(abs(a),axis=1).astype(np.int64)

def block_rank(weights,groups,policy='block',seed=0):
    w=np.asarray(weights,float);g=np.asarray(groups)
    if w.ndim!=1 or g.shape!=w.shape or not np.isfinite(w).all() or np.any((w<0)|(w>1)):raise ValueError('block receptive ABI')
    if policy in ('static','rank','shuffled_rank'):return physical_to_rank(w,policy,seed)
    if policy=='random_block':g=g[np.random.default_rng(seed).permutation(len(g))]
    elif policy!='block':raise ValueError('block policy')
    p=np.arange(len(w))
    for k in np.unique(g):
        ix=np.flatnonzero(g==k);ordered=ix[np.argsort(-w[ix],kind='stable')];p[ordered]=ix
    return p

def block_pack(g,alpha,branch,ff,contacts,weights,maps):
    groups=branch_groups(alpha);mm={k:Mapped(m,block_rank(weights,groups,getattr(m,'policy','static'),getattr(m,'seed',0))) for k,m in maps.items()}
    return receiver_pack(g,alpha,branch,ff,contacts,weights,mm)

@contextmanager
def scoped_block():
    import receiver_adapter
    old=receiver_adapter.receiver_pack;receiver_adapter.receiver_pack=block_pack
    try:yield
    finally:receiver_adapter.receiver_pack=old
