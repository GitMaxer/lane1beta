"""Inference-only history; one push per physical tick.

Public observations are copies. Private views are only for trusted synchronous
readers, never for writes or retention across a push.
"""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class Snapshot:
    buffer: torch.Tensor
    cursor: int
    ticks: int

class RingHistory:
    def __init__(self, depth, initial):
        if type(depth) is not int or depth<1 or initial.ndim!=2 or initial.dtype not in (torch.float32,torch.float64):
            raise ValueError("geometry")
        self.depth=depth
        self._buffer=initial.detach().new_zeros((depth,*initial.shape))
        self._cursor=0
        self._ticks=0

    @property
    def ticks(self): return self._ticks

    @property
    def cursor(self): return self._cursor

    @property
    def buffer(self): return self._buffer.clone()

    def _validate_geometry(self,state):
        if state.shape!=self._buffer.shape[1:] or state.dtype!=self._buffer.dtype or state.device!=self._buffer.device:
            raise ValueError("state geometry")

    @torch.no_grad()
    def _push_validated(self,state):
        self._validate_geometry(state)
        cursor=(self._cursor-1)%self.depth
        self._buffer[cursor].copy_(state)
        self._cursor=cursor
        self._ticks+=1

    @torch.no_grad()
    def push(self,state):
        self._validate_geometry(state)
        if not bool(torch.isfinite(state).all()):
            raise ValueError("nonfinite history")
        self._push_validated(state)

    def _lag_view(self,delay):
        if type(delay) is not int or not 1<=delay<=self.depth:
            raise ValueError("delay")
        return self._buffer[(self._cursor+delay-1)%self.depth]

    def lag(self,delay):
        return self._lag_view(delay).clone()

    def snapshot(self):
        return Snapshot(self._buffer.clone(),self._cursor,self._ticks)

    @torch.no_grad()
    def restore(self,snapshot):
        if not isinstance(snapshot,Snapshot) or type(snapshot.ticks) is not int or snapshot.ticks<0 or type(snapshot.cursor) is not int or snapshot.cursor!=(-snapshot.ticks)%self.depth:
            raise ValueError("snapshot clock")
        b=snapshot.buffer
        if b.shape!=self._buffer.shape or b.dtype!=self._buffer.dtype or b.device!=self._buffer.device or not bool(torch.isfinite(b).all()):
            raise ValueError("snapshot buffer")
        if snapshot.ticks<self.depth:
            for d in range(snapshot.ticks+1,self.depth+1):
                if bool(b[(snapshot.cursor+d-1)%self.depth].count_nonzero()):
                    raise ValueError("unwritten history")
        self._buffer.copy_(b)
        self._cursor=snapshot.cursor
        self._ticks=snapshot.ticks

    @torch.no_grad()
    def reset(self):
        self._buffer.zero_()
        self._cursor=0
        self._ticks=0

    @torch.no_grad()
    def _deliver_validated(self,mesh):
        if mesh.depth>self.depth or mesh.n!=self._buffer.shape[-1] or mesh.dtype!=self._buffer.dtype or mesh.device!=self._buffer.device:
            raise ValueError("mesh geometry")
        out=torch.zeros_like(self._buffer[0])
        for delay,w in mesh._groups:
            out.add_(torch.sparse.mm(w,self._lag_view(delay).T).T)
        return out

    @torch.no_grad()
    def deliver(self,mesh):
        out=self._deliver_validated(mesh)
        if not bool(torch.isfinite(out).all()):
            raise ValueError("delivery overflow")
        return out
