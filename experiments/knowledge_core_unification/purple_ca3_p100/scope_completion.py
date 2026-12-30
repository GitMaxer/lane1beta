"""Experimental, owner-local ordered CA3 separation and native cleanup adapter.

This scoped shadow bank is NOT a native owner, fact authority, learned episode
trace or decoder. It has no answer outputs. The finite source/request grammar
is intentionally narrow and fail-closed. Native full-score arithmetic is
unchanged, with no arbitrary new retrieval or apical thresholds.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib, re
from types import SimpleNamespace
import torch
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.parts.readout_math import ReadoutMath

FIELDS=("w_ca3_attractors","w_ca3_sdr","w_ca3_salience","sdr_column_usage")
MERGE=.985
# Strict independently observable occurrence and request; no target or label.
HEADER=re.compile(r"^(?:Record: |For |Regarding )([A-Za-z]+) ([a-z]+) before ([A-Za-z]+)\. ([A-Za-z ?]+[.?])$")
ROLE_REQUESTS={
    "Report the badge of the actor before.":"first",
    "Which badge belongs to the initial actor?":"first",
    "Give the earlier participant badge.":"first",
    "Report the badge of the actor after.":"second",
    "Which badge belongs to the final actor?":"second",
    "Give the later participant badge.":"second",
    "Report the badge sequence from before to after.":"ordered",
    "Give the badges in chronological order.":"ordered",
    "Which badge sequence is earlier to later?":"ordered",
}
@dataclass(frozen=True)
class Scope:
    owner: str
    left: str
    action: str
    relation: str
    right: str
    role: str

def observed_scope(owner,prompt):
    if not isinstance(owner,str) or not owner or type(prompt) is not str:
        return None
    m=HEADER.fullmatch(prompt)
    if m is None:return None
    left,action,right,request=m.groups()
    if left==right or request not in ROLE_REQUESTS:return None
    return Scope(owner,left,action,"before",right,ROLE_REQUESTS[request])

class Bank(SimpleNamespace):
    def __init__(self,src=None,rows=None):
        if src is None:
            super().__init__(w_ca3_attractors=torch.empty((0,64)),w_ca3_sdr=torch.empty((0,2048)),
                w_ca3_salience=torch.empty(0),sdr_column_usage=torch.ones(2048),apical_min_resonance=MERGE)
        else:
            idx=slice(None) if rows is None else list(rows)
            super().__init__(**{k:getattr(src,k)[idx].clone() for k in FIELDS[:3]},
                sdr_column_usage=src.sdr_column_usage.clone(),apical_min_resonance=MERGE)
    def _compute_cortical_sdr2048(self,ids,normalize=True):
        return ReadoutMath.compute_cortical_sdr2048(ids,normalize)
    def digest(self):
        h=hashlib.sha256()
        for k in FIELDS:
            t=getattr(self,k);h.update(k.encode());h.update(str(tuple(t.shape)).encode());h.update(t.numpy().tobytes())
        return h.hexdigest()
    def valid(self):
        n=len(self.w_ca3_attractors)
        return all(getattr(self,k).dtype==torch.float32 and getattr(self,k).device.type=="cpu"
                   and tuple(getattr(self,k).shape)==shape and torch.isfinite(getattr(self,k)).all()
                   for k,shape in zip(FIELDS,((n,64),(n,2048),(n,),(2048,)))) and bool((self.sdr_column_usage>0).all())

@dataclass(frozen=True)
class Decision:
    status:str
    row:int|None
    reason:str
    score:float=0.
    vector:torch.Tensor|None=None
    candidates:tuple=()
    telemetry:tuple=()

class OrderedCompletion:
    """Bounded isolated candidate; never modifies native owner's tensors."""
    def __init__(self,owner,initial=None,limit=4096,source_only=False):
        if type(limit)is not int or not 1<=limit<=4096:raise ValueError("capacity")
        self.owner=owner;self.bank=Bank(initial); self.map={};self.seen={};self.limit=limit;self.source_only=source_only
        if not self.bank.valid() or len(self.bank.w_ca3_attractors):raise ValueError("requires isolated empty bank")
    @torch.no_grad()
    def observe(self,prompt,receipt,q,stimulus_ids,response_content_ids,gain,owner=None):
        """One actual observed write. Idempotent only for exact receipt replay;
        distinct observed exposure may merge only within SAME scoped source.
        Divergent q/overflow refuses without mutation, and no global overwrite.
        Teacher content is allowed only in native training SDR, never query key.
        """
        owner=self.owner if owner is None else owner
        key=observed_scope(owner,prompt)
        if owner!=self.owner or key is None:return Decision("REFUSE",None,"scope")
        if (type(receipt)is not str or not receipt or not isinstance(q,torch.Tensor) or q.shape!=(64,)
                or q.dtype!=torch.float32 or not torch.isfinite(q).all() or abs(float(q.norm())-1)>2e-5):
            return Decision("REFUSE",None,"invalid-source-write")
        if not isinstance(gain,(int,float)) or not torch.isfinite(torch.tensor(gain)) or not 0<=gain<=10:
            return Decision("REFUSE",None,"invalid-gain")
        if any(type(x)is not int or x<0 for x in list(stimulus_ids)+list(response_content_ids)):
            return Decision("REFUSE",None,"invalid-token-ids")
        # No answer target sequence; same occurrence receipt cannot be silently changed.
        fingerprint=(key,hashlib.sha256(q.numpy().tobytes()).hexdigest(),tuple(stimulus_ids),tuple(response_content_ids),float(gain))
        if receipt in self.seen:
            if self.seen[receipt]!=fingerprint:return Decision("REFUSE",None,"receipt-conflict")
            return Decision("DUPLICATE",self.map[key],"exact-replay")
        old=self.map.get(key)
        bank=self.bank
        if old is None and len(bank.w_ca3_attractors)>=self.limit:return Decision("REFUSE",None,"capacity")
        if old is not None and float(bank.w_ca3_attractors[old]@q)<MERGE:
            return Decision("REFUSE",old,"same-scope-q-below-native-merge")
        stage=Bank(bank,[] if old is None else [old])
        result=ReadoutBanks._imprint_ca3_pole(stage,q,list(stimulus_ids),[] if self.source_only else list(response_content_ids),float(gain))
        if result!=0 or len(stage.w_ca3_attractors)!=1 or not stage.valid():return Decision("REFUSE",None,"native-rejected")
        candidate=Bank(bank)
        row=len(bank.w_ca3_attractors) if old is None else old
        for k in FIELDS[:3]:
            if old is None:setattr(candidate,k,torch.cat((getattr(bank,k),getattr(stage,k)),dim=0))
            else:getattr(candidate,k)[row].copy_(getattr(stage,k)[0])
        candidate.sdr_column_usage=stage.sdr_column_usage
        if not candidate.valid():return Decision("REFUSE",None,"invalid-candidate")
        for idx in range(len(bank.w_ca3_attractors)):
            if idx!=old and any(not torch.equal(getattr(candidate,k)[idx],getattr(bank,k)[idx]) for k in FIELDS[:3]):
                raise AssertionError("unrelated row changed")
        self.bank=candidate;self.map[key]=row;self.seen[receipt]=fingerprint
        return Decision("APPEND" if old is None else "MERGE",row,"native-address-only")
    @torch.no_grad()
    def cleanup(self,prompt,q,sdr,recent=None,owner=None,claimed_scope=None):
        """Score actual fresh clause q/SDR with native cleanup on the only
        eligible source row. Return no authority or synthetic answer.
        A caller may assert its independently observed scope but cannot select
        arbitrary row; source/request parser is rerun and exact equality checked.
        """
        owner=self.owner if owner is None else owner
        key=observed_scope(owner,prompt)
        if owner!=self.owner or key is None or claimed_scope is not None and claimed_scope!=key:
            return Decision("REFUSE",None,"scope")
        row=self.map.get(key)
        if row is None:return Decision("REFUSE",None,"unobserved-source-role")
        if not isinstance(q,torch.Tensor) or q.shape!=(64,) or not torch.isfinite(q).all() or not q.norm():
            return Decision("REFUSE",None,"invalid-query")
        if sdr is not None and (not isinstance(sdr,torch.Tensor) or sdr.shape!=(2048,) or not torch.isfinite(sdr).all()):
            return Decision("REFUSE",None,"invalid-sdr")
        candidate=Bank(self.bank,[row])
        vector,poles=ReadoutMath.clean_up_stimulus_in_ca3_attractor(candidate,q,q_sdr2048=sdr,recent_poles=recent)
        tel=tuple(getattr(candidate,k) for k in ("last_top_pole_idx","last_top_pole_resonance","last_top_pole_salience","last_ca3_no_match","last_consolidated_boost_applied"))
        if not poles:return Decision("NO_MATCH",None,"native-cleanup-no-match",vector=vector,telemetry=tel)
        return Decision("CANDIDATE",row,"native-cleanup-score",float(poles[0][0]),vector,tuple(poles),tel)
