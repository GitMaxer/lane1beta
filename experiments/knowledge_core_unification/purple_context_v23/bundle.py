"""Only consolidate a genuinely complete jointly locally qualified teaching episode."""
import torch
from credit import Anchor,Bank,NativeCredit,req
EOS=50256
class EpisodeBank(Bank):
    def __init__(self,qualified_now,cap=32):
        super().__init__(cap)
        self.qualified_now=qualified_now;self.episodes={};self.complete=0;self.rejected=0;self.positions=0;self.incomplete=0
    def propose(self,key,source,target,read,qualified):
        req(not self.closed and len(key)==7 and type(key[-1])is int and 0<=key[-1]<512 and type(target)is int and 0<=target<50257 and read.ndim==1 and bool(torch.isfinite(read).all()),"current actual teacher read")
        # Each actual source occurs once per wave. A missed silent position
        # can never create an invented read or be recovered from another wrapper.
        q=self.episodes.setdefault(source,[])
        req(not q or q[-1].key[:-1]==key[:-1]and q[-1].key[-1]<key[-1]and q[-1].target!=EOS,"actual ordered same-source position")
        q.append(Anchor(key,source,target,read.detach().clone()))
        if target!=EOS:return "episode_observed"
        self.positions+=len(q)
        complete=[a.key[-1]for a in q]==list(range(key[-1]+1))and key[-1]>0
        all_now=complete and all(self.qualified_now(a.read,a.target)for a in q)
        if not all_now:
            self.rejected+=1;self.incomplete+=int(not complete);del self.episodes[source]
            return "episode_refused"
        self.complete+=1
        # All-or-none admission: don't reserve half a new bundle when capped.
        new=[a for a in q if a.key not in self.active and a.key not in self.pending]
        if len(self.active)+len(self.pending)+len(new)>self.cap:
            del self.episodes[source];return "episode_cap"
        for a in q:super().propose(a.key,a.source,a.target,a.read,True)
        del self.episodes[source];return "episode_local_joint"
    def commit(self,captured):
        leftovers=len(self.episodes);self.incomplete+=leftovers;self.episodes.clear()
        groups={}
        for a in self.pending.values():groups.setdefault((a.key[:-1],a.source),[]).append(a)
        eligible={k:all(captured(a)for a in q)for k,q in groups.items()}
        out=super().commit(lambda a:eligible[(a.key[:-1],a.source)])
        out.update(joint_local_episodes=self.complete,rejected_episodes=self.rejected,missing_eos_or_position=self.incomplete,observed_positions=self.positions)
        self.complete=self.rejected=self.positions=self.incomplete=0
        return out
    def close(self):
        self.episodes.clear();super().close()

class EpisodeCredit(NativeCredit):
    def __init__(self,core,writer,query,mode):
        req(mode=="hard","same native bounded compensation")
        super().__init__(core,writer,query,mode)
        def now(read,target):
            col=self.loop.token_to_col[target]
            scores=read@self.loop.w_projector
            score=float(scores[col]);r=scores.clone();r[col]=-torch.inf
            return score>float(r.max())
        self.bank=EpisodeBank(now)
