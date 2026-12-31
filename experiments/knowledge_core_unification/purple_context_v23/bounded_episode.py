"""Detached bounded transactional P23 complete-response anchor reference.

Original native P23 evidence remains unchanged. This check is teacher-only
local confirmation, not evidence that a free response was acquired.
"""
import torch
from credit import Anchor,Bank,req
EOS=50256
MAX_OPEN=24
MAX_INFLIGHT_CELLS=65536
MAX_WIDTH=4096

def read_ok(x):
    return (type(x)is torch.Tensor and x.device.type=="cpu"and x.dtype==torch.float32 and
            x.ndim==1 and 0<x.numel()<=MAX_WIDTH and bool(torch.isfinite(x).all())and float(x.norm())>0.)
def text(x):
    return type(x)is str and 0<len(x)<=256

class BoundedEpisodeBank(Bank):
    def __init__(self,qualified_now,cap=32):
        super().__init__(cap)
        req(callable(qualified_now),"current local qualification")
        self.qualified_now=qualified_now;self.episodes={};self.bundles={}
        self.complete=0;self.rejected=0;self.positions=0;self.incomplete=0;self.width=None
    def _cells(self):
        return sum(a.read.numel()for q in self.episodes.values()for a in q)+sum(
            a.read.numel()for q in self.bundles.values()for a in q)
    def propose(self,key,source,target,read,qualified):
        req(not self.closed and type(key)is tuple and len(key)==7 and all(text(x)for x in key[:-1])and
            type(key[-1])is int and 0<=key[-1]<512 and text(source)and type(target)is int and
            0<=target<50257 and type(qualified)is bool and read_ok(read),"bounded actual local teacher read")
        req(self.width is None or self.width==read.numel(),"same native feature width")
        prior=self.episodes.get(source,())
        req(prior or len(self.episodes)<MAX_OPEN,"inflight source cap")
        req(not prior or prior[-1].key[:-1]==key[:-1]and prior[-1].key[-1]<key[-1]and prior[-1].target!=EOS,"actual ordered same-source position")
        req(self._cells()+read.numel()<=MAX_INFLIGHT_CELLS,"inflight native read budget")
        item=Anchor(key,source,target,read.detach().clone())
        bundle=(*prior,item)
        if target!=EOS:
            self.episodes[source]=bundle;self.width=read.numel();return "episode_observed"
        complete=key[-1]>0 and [a.key[-1]for a in bundle]==list(range(key[-1]+1))
        all_now=complete and all(self.qualified_now(a.read,a.target) is True for a in bundle)
        if not all_now:
            self.positions+=len(bundle);self.rejected+=1;self.incomplete+=int(not complete)
            self.episodes.pop(source,None);return "episode_refused"
        # Preflight all keys and target conflicts before any map mutation.
        staged={}
        for a in bundle:
            old=self.active.get(a.key)or self.pending.get(a.key)
            if old is not None:req(old.target==a.target,"same canonical source/position has contradictory teacher")
            else:staged[a.key]=Anchor(a.key,a.source,a.target,(a.read/a.read.norm()).clone())
        if len(self.active)+len(self.pending)+len(staged)>self.cap:
            self.positions+=len(bundle);self.complete+=1;self.episodes.pop(source,None);return "episode_cap"
        if staged:
            group=(key[:-1],source)
            req(group not in self.bundles,"duplicate pending bundle")
            # Full original episode must independently validate at commit,
            # including positions whose canonical anchors already existed.
            self.bundles[group]=bundle
            self.pending.update(staged)
        self.width=read.numel();self.positions+=len(bundle);self.complete+=1;self.episodes.pop(source,None)
        return "episode_local_joint"
    def commit(self,captured):
        req(not self.closed and callable(captured),"current native capture predicate")
        # No partial active mutation if any capture predicate unexpectedly raises.
        eligible={k:all(captured(a) is True for a in q)for k,q in self.bundles.items()}
        staged={}
        for k,a in self.pending.items():
            group=(a.key[:-1],a.source);req(group in eligible,"unbound pending episode")
            if eligible[group]:staged[k]=a
        admitted=len(staged);refused=len(self.pending)-admitted
        self.active.update(staged);self.pending.clear();self.bundles.clear()
        self.incomplete+=len(self.episodes);self.episodes.clear()
        out=dict(admitted=admitted,refused=refused,active=len(self.active),
                 joint_local_episodes=self.complete,rejected_episodes=self.rejected,
                 missing_eos_or_position=self.incomplete,observed_positions=self.positions)
        self.complete=self.rejected=self.positions=self.incomplete=0
        return out
    def close(self):
        self.episodes.clear();self.bundles.clear();self.width=None;super().close()
