"""Source-qualified physical CA3 retrieval restricted to observed bank evidence.

This is a candidate retrieval policy, not token prediction. A trained bank row
is an address and observed source posterior; no answer, target id or semantic
role label can enter. Candidate posterior and row lineage must be current.
The phase-free baseline is unchanged when its own selected row agrees.
"""
from dataclasses import dataclass
import numpy as np
from .gate import classify,tv,check,require
from ..blue_wave17_hypergraph.native_candidate import hasharray

@dataclass(frozen=True)
class Decision:
    status:str
    row:int|None
    pole:tuple|None
    distance:float|None
    similarity:float|None

def build_bank(witnesses,actual_final,model_pin):
    """Only final observed native row/digest plus repeated TRAIN witness.
    Ignore foreign/unqualified hashes. Exact numeric copies are immutable.
    """
    bank={}
    for r in actual_final:
        index=r.get('index')
        w=witnesses.get(index)
        if w is None or w.model_pin!=model_pin or r.get('selected_sha')!=w.pole_sha:continue
        p=np.asarray(r['selected'],dtype=np.float32);require(p.shape==(64,)and np.isfinite(p).all()and np.linalg.norm(p)>1e-12,'actual bank pole')
        require(hasharray(p)==w.pole_sha,'actual physical pole hash')
        v=tuple(map(float,p))
        require(index not in bank or bank[index]==v,'row hash changed')
        bank[index]=v
    return bank

def select(witnesses,bank,selected_index,selected_sha,posterior,model_pin,q,*,mode='qualified',threshold=.5,compatibility=.05):
    """When real selected row conflicts, choose nearest independent source-compatible
    observed physical row. The strongest comparison changes only posterior relation,
    and uses the same bank, confidence threshold, query norm and similarity rule.
    No unobserved address formation is being asserted.
    """
    require(mode in ('qualified','derange1','derange2','nearest')and 0<=compatibility<threshold<1,'fixed candidate policy')
    p=check(posterior);state,d=classify(witnesses,selected_index,selected_sha,p,model_pin,threshold=threshold)
    if state!='source_conflict':return Decision(state,None,None,d,None)
    target=tuple(np.roll(p,1 if mode=='derange1' else 2))if mode.startswith('derange')else p
    x=np.asarray(q,dtype=float);require(x.shape==(64,)and np.isfinite(x).all()and np.linalg.norm(x)>1e-12,'actual query')
    x=x/np.linalg.norm(x)
    candidates=[]
    for i,w in witnesses.items():
        if i not in bank or w.model_pin!=model_pin:continue
        v=np.asarray(bank[i],float);require(hasharray(v)==w.pole_sha,'stale physical bank')
        dist=tv(target,w.posterior)
        if mode!='nearest' and dist>compatibility:continue
        similarity=float(x@(v/np.linalg.norm(v)));candidates.append((similarity,i,dist,v))
    if not candidates:return Decision('no_qualified_compatible_row',None,None,d,None)
    candidates.sort(key=lambda item:(-item[0],item[1]))
    score,i,dist,v=candidates[0]
    # Stable deterministic tie only when same exact physical row; otherwise refuse.
    if len(candidates)>1 and abs(score-candidates[1][0])<1e-8 and not np.array_equal(v,candidates[1][3]):
        return Decision('ambiguous_compatible_row',None,None,d,None)
    return Decision('compatible_observed_row',i,tuple(map(float,v)),dist,score)
