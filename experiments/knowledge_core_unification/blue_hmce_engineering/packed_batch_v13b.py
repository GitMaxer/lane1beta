"""Bounded-cache batch variant of exact V13. Initial V13 receipts remain immutable."""
from __future__ import annotations
import numpy as np
from packed_bridge_v13 import PackedBridge
from typed_geometry import require

# Static engineering choice; no source/target-dependent tuning or runtime learning.
TILE_BYTES=128*1024
class BoundedBatchBridge(PackedBridge):
    def predict_batch(self,x):
        x=np.asarray(x);require(x.ndim==2 and x.shape[1]==self.shape.nin and x.shape[0]<=1024,'bounded batch shape')
        d=np.result_type(x.dtype,self.val.dtype);row_bytes=d.itemsize*self.shape.nout*self.shape.width
        if d!=np.dtype('float64')or row_bytes>=TILE_BYTES//2:
            # At large single-query footprint do not construct batch-wide gather.
            if len(x)==0:return np.empty((0,self.shape.nout),dtype=d)
            return np.stack([self.predict(row)for row in x])
        stride=max(1,TILE_BYTES//row_bytes)
        y=np.empty((len(x),self.shape.nout),dtype=d)
        for i in range(0,len(x),stride):
            # np.take yields C-order last axis (edge order), preserve R11 pairwise
            # sum. Upcast float32 before multiplication exactly as native NumPy
            # mixed product. In-place multiply removes separate product scratch.
            a=np.take(x[i:i+stride],self.support,axis=1).astype(d,copy=False)
            np.multiply(self.val[None,...],a,out=a)
            y[i:i+stride]=np.sum(a,axis=2)
        return y
    def batch_policy(self,x):
        d=np.result_type(np.asarray(x).dtype,self.val.dtype);row=d.itemsize*self.shape.nout*self.shape.width
        return dict(static_tile_bytes=TILE_BYTES,row_bytes=row,policy='scalar_exact_fallback'if d!=np.dtype('float64')or row>=TILE_BYTES//2 else'packed_tiled_inplace',
                    rows_per_tile=1 if d!=np.dtype('float64')or row>=TILE_BYTES//2 else max(1,TILE_BYTES//row))
