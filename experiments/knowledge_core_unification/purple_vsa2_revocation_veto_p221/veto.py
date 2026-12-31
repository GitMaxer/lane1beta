"""Conservative monotone-removal candidate gate; deletion cannot supply evidence."""
from ..purple_vsa2_revocation_factor_p219.search import Search,Receipt

class Veto:
    def __init__(self,history,live,books):
        if type(history) is not Search or type(live) is not Search or history.base!=live.base or history.prev is not None:raise ValueError('full negative witness inventory')
        p=live
        while p.prev is not None:p=p.prev
        if p is not history:raise ValueError('foreign tombstone lineage')
        self.history=history;self.live=live;self.books=books
    def read(self,q,receipt=None):
        import numpy as np
        sha=self.history._query(q)[0]
        if receipt is None:receipt=self.history.full(q)
        elif type(receipt) is not Receipt or receipt.query_sha!=sha or receipt.generation!=self.history.pin or self.history._issued.get(id(receipt)) is not receipt:raise ValueError('unqualified historical query receipt')
        k=self.history.result(receipt)
        if k is None:return None,'historical_ambiguity',receipt
        if k[0] not in self.live.live_a or k[1] not in self.live.live_b:return None,'retired_winner',receipt
        w=len(q);g=w*3//4;bound=np.prod(np.stack([b[j] for b,j in zip(self.books,k)]),axis=0,dtype=np.int16)
        if int(bound[:g]@q[:g])<.5*g or int(bound[g:]@q[g:])<.5*(w-g):return None,'historical_rail_refused',receipt
        return k,'candidate_only',receipt
