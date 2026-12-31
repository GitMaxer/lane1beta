"""Lossless query-mode dispatch; one packed shared codebook, two exact kernels."""
import numpy as np
from ..purple_vsa2_certified_tri_exit_p245.search import Search as Early
from ..purple_vsa2_specialized_tri_kernel_p229.search import Shared,lib
class Dispatch(Early):
    def __init__(self,books):
        super().__init__(books);lib()
    def solve_certified(self,q):
        q=np.asarray(q)
        # Weighted or erased coordinates can lead to ambiguous fallback. This
        # only selects exact computation method; never selects knowledge.
        if np.any(np.abs(q)!=1):
            raw=Shared.raw(self,q);a,b=Shared.qualified(self,q,raw)
            return (None if a is not None and b is not None and a!=b else a if a is not None else b),'direct_weighted'
        return super().solve_certified(q)
