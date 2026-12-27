"""Inference-only history; one push per physical tick."""
import torch

class RingHistory:
    def __init__(self, depth, initial):
        if type(depth) is not int or depth<1 or initial.ndim!=2:
            raise ValueError("geometry")
        self.depth=depth
        self.buffer=initial.detach().new_zeros((depth,*initial.shape))
        self.cursor=0
        self.ticks=0
    @torch.no_grad()
    def push(self, state):
        if state.shape!=self.buffer.shape[1:] or state.dtype!=self.buffer.dtype or state.device!=self.buffer.device:
            raise ValueError("state geometry")
        self.cursor=(self.cursor-1)%self.depth
        self.buffer[self.cursor].copy_(state)
        self.ticks+=1
    def lag(self, delay):
        if type(delay) is not int or not 1<=delay<=self.depth:
            raise ValueError("delay")
        return self.buffer[(self.cursor+delay-1)%self.depth]
    @torch.no_grad()
    def deliver(self, mesh):
        if mesh.depth>self.depth or mesh.n!=self.buffer.shape[-1]:
            raise ValueError("mesh geometry")
        out=torch.zeros_like(self.buffer[0])
        for delay,w in mesh.groups:
            out.add_(torch.sparse.mm(w,self.lag(delay).T).T)
        return out
