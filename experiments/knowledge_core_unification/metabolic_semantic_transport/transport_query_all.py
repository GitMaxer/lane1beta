"""RFC27 detached same-call shared forward computation.

Scope: exact ordinary Transport/Corner/Residual implementation. No cached
result survives a call, no fit/physics/plan/threshold/role/source changes.
Pure NumPy FP64, synchronous caller owns immutable fitted model for call.
Unknown subclasses and larger query matrices use original repeated query.
Historical runner and receipt hashes remain unchanged.
"""
from transport import Transport,Corner,Residual,LinearAtlas,MODES,query_rows
import numpy as np

def query_all_reference(model,U):
    return {m:model.query(U,m) for m in MODES}

def _ordinary(model,U):
    return (type(model) is Transport and len(model.corners)==4 and
            len(U)<=384 and all(type(c) is Corner and type(c.linear) is LinearAtlas and
                type(c.residual) is Residual and c.linear.C.shape==(1536,8) and
                not ({"query","backbone"} & vars(c).keys()) and
                "query" not in vars(c.residual)
                for c in model.corners) and
            all(type(getattr(model,n)) is Residual and "query" not in vars(getattr(model,n))
                for n in ("local","uniform","soft")) and
            not ({"query","prior","weights"} & vars(model).keys()))

def query_all(model,U):
    """Return all five independently owned predictions, same arithmetic.

    Reuse current-call Corner outputs and the identical uniform prior. The
    original einsum contraction and operation order inside each mode remain.
    Does not certify approximate/native transport, nor arbitrary mutable or
    concurrent Python monkey-patching.
    """
    U=query_rows(U)
    if not _ordinary(model,U):
        return query_all_reference(model,U)
    corners=[c.query(U) for c in model.corners]
    stale=corners[0]
    Y=np.stack(corners,axis=1)
    del corners
    bilinear=np.einsum("nk,nkf->nf",model.weights(U,False),Y)
    soft=np.einsum("nk,nkf->nf",model.weights(U,True),Y)
    del Y
    return {"stale":stale,"bilinear":bilinear,"sparse_local":model.local.query(U),
            "transport":bilinear+model.uniform.query(U),
            "event_transport":soft+model.soft.query(U)}
