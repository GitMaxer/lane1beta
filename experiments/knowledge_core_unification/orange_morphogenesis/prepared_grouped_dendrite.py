"""M97 exact fixed-afferent grouped input preparation, not a pruning method.

Only this disposable instance owns the cached shards. Explicit rebuild on
rich-field or layout change; no use with mutable/energy-matched layouts.
Native group dynamics and all weight slots are unchanged.
"""
import torch
from .grouped_widened_dendrite import GroupedWidenedDendrite

class PreparedGroupedDendrite(GroupedWidenedDendrite):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.prepare()
    def prepare(self):
        if self.native_d!=64 or self.microfields.match_energy:
            raise ValueError('fixed ordinary 64D group layout only')
        self._prepared_rich=tuple(self.rich.index_select(0,idx.to(self.rich.device)-64).detach().clone() for idx in self.microfields.shards)
        self._rich_version=self.rich._version
        self._rich_ref=self.rich
        self._shard_refs=tuple(self.microfields.shards)
        self._shard_versions=tuple(idx._version for idx in self._shard_refs)
    def step(self,x_in,soma_spikes,apical_potential=None,dt=1.,*,plateau_receipt=None):
        if x_in.shape[-1]!=self.native_d:raise ValueError('unchanged cue width')
        if (self.microfields.match_energy or self.rich is not self._rich_ref or self.rich._version!=self._rich_version or
            len(self.microfields.shards)!=len(self._shard_refs) or any(a is not b or a._version!=v for a,b,v in zip(self.microfields.shards,self._shard_refs,self._shard_versions))):
            raise RuntimeError('changed fixed field: explicitly prepare again')
        x=x_in.unsqueeze(0) if x_in.ndim==1 else x_in
        norm=torch.linalg.vector_norm(x,dim=-1,keepdim=True)
        inputs=[torch.cat((x,r.to(x)*norm*self.gain),dim=-1) for r in self._prepared_rich]
        for t in self.microfields.groups:t.theta_ca=self.theta_ca
        s=self.microfields.step_split(inputs,soma_spikes,apical_potential,dt=dt,plateau_receipt=plateau_receipt)
        self._sync()
        return s
