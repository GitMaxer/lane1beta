"""Experimental, detached source-local training-feature risk read.

No new weight, held answer, native generation, or replay execution. Source
caller must supply actual native ONSET observations and current authority.
"""
from dataclasses import dataclass
import hashlib,base64,math
import numpy as np
import torch

def require(x,m):
    if not x:raise ValueError(m)

@dataclass(frozen=True)
class Observation:
    source:str
    pair_id:str
    target:int
    feature_bytes:bytes
    feature_sha:str

class FrozenMarginBank:
    def __init__(self,width=516,cap=512):
        require(type(width)is int and 0<width<=4096 and type(cap)is int and 0<cap<=4096,"bounded risk memory")
        self.width=width;self.cap=cap;self._records={};self._candidates={50256};self._sealed=False
    def observe(self,guard,pair):
        """Join actual local ONSET guard record with actual native pair receipt.

        The trusted native acquisition caller owns the provenance. This class
        does not by itself prove caller or actual source currentness.
        """
        require(not self._sealed and guard["role"]=="ONSET"and guard["lesson_id"]==pair["lesson_id"],"actual same ONSET lesson")
        sid=pair["lesson_id"].split("-",2)[2];r=pair["actual"][0]
        require(r["loss_status"]=="scored"and r["pair_id"]==pair["pair_id"]and r["target_position"]==0 and r["prefix_ids"]==[] and r["target_token_id"]==guard["target"],"actual scored native ONSET identity")
        f=guard["feature"];raw=base64.b64decode(f["b64"],validate=True)
        require(f["shape"]==[self.width]and f["dtype"]=="float32"and len(raw)==4*self.width and hashlib.sha256(raw).hexdigest()==f["sha256"]and np.isfinite(np.frombuffer(raw,dtype=np.float32)).all(),"exact bounded actual feature")
        require(sid in self._records or len(self._records)<self.cap,"bounded source feature bank")
        target=r["target_token_id"];require(type(target)is int and target>=0 and target!=50256,"actual acquired content target")
        self._records[sid]=Observation(sid,pair["pair_id"],target,raw,f["sha256"]);self._candidates.add(target)
    def seal(self):self._sealed=True
    def risk(self,W,token_ids,sources):
        require(self._sealed and isinstance(W,torch.Tensor)and W.ndim==2 and W.shape==(self.width,len(token_ids))and W.device.type=="cpu","explicit actual current CPU projector")
        ids=tuple(token_ids);require(len(ids)==len(set(ids)),"unique actual vocabulary")
        cols={x:i for i,x in enumerate(ids)};candidate=tuple(sorted(self._candidates));require(all(x in cols for x in candidate),"actual observed candidate vocabulary")
        source=tuple(sources);require(len(source)==len(set(source))and len(source)<=self.cap,"explicit current source inventory")
        M=W.detach()[:,[cols[x]for x in candidate]].double().numpy();require(np.isfinite(M).all(),"finite projected current weights")
        out={}
        for sid in source:
            x=self._records.get(sid)
            if x is None:continue
            f=np.frombuffer(x.feature_bytes,dtype=np.float32).astype(np.float64);scores=f@M
            k=candidate.index(x.target);others=np.delete(scores,k)
            margin=float(scores[k]-others.max());out[sid]=dict(margin=margin,risk=float(np.logaddexp(0.,-margin)),pair_id=x.pair_id,target=x.target,feature_sha=x.feature_sha)
        return out
    @property
    def feature_bytes(self):return sum(len(r.feature_bytes)for r in self._records.values())

def window_probabilities(native,windows,risk,eligible,mixture=.5):
    """Bounded mixture over native contiguous seed windows, not a replay action.

    Each window holds actual source IDs (or None if unbound). Caller supplies
    current source qualification. Missing risk or stale identity contributes
    zero and never becomes source permission. Preserve full native support.
    """
    p=np.asarray(native,dtype=np.float64);require(p.ndim==1 and len(p)==len(windows)>0 and np.isfinite(p).all()and np.all(p>=0)and p.sum()>0,"actual native seed probabilities")
    p=p/p.sum();require(type(mixture)in (float,int)and 0<=mixture<1,"bounded mixture preserves positive native support")
    allowed=set(eligible);values=[]
    for window in windows:
        require(type(window)in (list,tuple)and 0<len(window)<=512,"actual bounded native window")
        v=[float(risk[s]["risk"])if s in allowed and s in risk else 0. for s in window]
        require(all(math.isfinite(x)and x>=0 for x in v),"finite source risk")
        values.append(sum(v)/len(v))
    weight=np.asarray(values,dtype=np.float64)*p
    if weight.sum()==0:return p.copy()
    out=(1-mixture)*p+mixture*weight/weight.sum()
    return out/out.sum()
