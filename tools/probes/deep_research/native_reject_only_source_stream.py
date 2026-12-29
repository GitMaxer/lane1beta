"""Research V662: exact reject-only streaming source-state admission.

Accept only after complete declared prompt order. A whole-prompt receipt
with a formerly positive row missing/nonpositive is sufficient for reject.
Rejected suffix is censored, not a continuous-margin certificate.
"""
from __future__ import annotations
import torch

class SourceRejectStream:
    def __init__(self,prompt_order,pre_keys,pre_content,pre_role,*,eos_token):
        self.order=tuple(prompt_order)
        if not self.order or len(set(self.order))!=len(self.order) or any(type(k) is not str or not k for k in self.order):
            raise ValueError("invalid declared source prompt order")
        if type(eos_token) is not int or len(set(pre_keys))!=len(pre_keys) or pre_content.shape!=(len(pre_keys),) or pre_role.shape!=pre_content.shape or not bool(torch.isfinite(pre_content).all()&torch.isfinite(pre_role).all()):
            raise ValueError("invalid prior actual source inventory")
        if any(len(k)!=3 or k[0] not in self.order or type(k[1]) is not int or type(k[2]) is not int for k in pre_keys):
            raise ValueError("foreign prior source key")
        self.protected={p:set() for p in self.order};self.eos=eos_token
        for key,c,r in zip(pre_keys,pre_content.tolist(),pre_role.tolist(),strict=True):
            if r>0 and (key[2]==eos_token or c>0):self.protected[key[0]].add(key)
        self.total=sum(len(x) for x in self.protected.values())
        self.index=0;self.rejected=False;self.witness=None
    def observe_whole_prompt(self,prompt,post_keys,post_content,post_role):
        if self.rejected or self.index>=len(self.order):raise RuntimeError("gate already resolved")
        if prompt!=self.order[self.index]:raise ValueError("source prompt order drift")
        if len(set(post_keys))!=len(post_keys) or post_content.shape!=(len(post_keys),) or post_role.shape!=post_content.shape or not bool(torch.isfinite(post_content).all()&torch.isfinite(post_role).all()):
            raise ValueError("invalid actual whole-prompt receipt")
        if any(len(k)!=3 or k[0]!=prompt or type(k[1]) is not int or type(k[2]) is not int for k in post_keys):
            raise ValueError("foreign actual source position")
        values={k:(c,r) for k,c,r in zip(post_keys,post_content.tolist(),post_role.tolist(),strict=True)}
        lost=[]
        for k in sorted(self.protected[prompt]):
            if k not in values:lost.append(dict(key=k,reason="missing_event"))
            else:
                c,r=values[k]
                if not(r>0 and (k[2]==self.eos or c>0)):lost.append(dict(key=k,reason="nonpositive"))
        self.index+=1
        if lost:
            self.rejected=True;self.witness=dict(prompt=prompt,prompt_index=self.index-1,lost=lost)
        return self.status()
    def status(self):
        if self.rejected:status="rejected"
        elif self.index<len(self.order):status="pending"
        elif self.total>0:status="admitted"
        else:status="rejected_no_positive_source"
        return dict(status=status,admitted=status=="admitted",protected=self.total,observed_prompts=self.index,
                    censored_prompts=len(self.order)-self.index,witness=self.witness,
                    complete_source_inventory=self.index==len(self.order))
