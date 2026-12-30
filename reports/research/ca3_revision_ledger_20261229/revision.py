"""Detached exact local CA3 revision under explicit append/merge-only contracts.
Not a live-owner transaction; no learned cortical or hippocampal rollback.
"""
from dataclasses import dataclass
import hashlib,json,math
from collections import defaultdict
import torch
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cognition.language.ca3_batch import TENSORS
ROWS=tuple(n for n in TENSORS if n!='sdr_column_usage')
class UnsafeRevision(ValueError):pass

def sha(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def state(ro):
    return {**{n:{'shape':list(getattr(ro,n).shape),'dtype':str(getattr(ro,n).dtype),'sha':sha(getattr(ro,n))} for n in TENSORS},'links':dict(ro.w_ca3_episode_links)}
def equal(a,b):return state(a)==state(b)
def new_readout(seed):return DendriticPlateauMatrixReadout(d_vec=64,d_dend=8192,seed=seed+1405)
def clone(ro,seed):
    r=new_readout(seed)
    for n in TENSORS:setattr(r,n,getattr(ro,n).clone())
    r.w_ca3_episode_links=dict(ro.w_ca3_episode_links)
    return r
@dataclass(frozen=True)
class Event:
    eid: str
    family: int
    original: tuple
    cue_ids: tuple
    q: torch.Tensor
    content: tuple
    response: tuple
    response_content: tuple
    gain: float

def record(e):
    return dict(eid=e.eid,family=e.family,original=e.original,cue_ids=e.cue_ids,q_sha=sha(e.q),content=e.content,response=e.response,response_content=e.response_content,gain=e.gain)
def seal(events,assign,links,ro):
    return hashlib.sha256(json.dumps(dict(events=[record(e) for e in events],assign=assign,links=links,state=state(ro)),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def support(ro,e):
    return (ro._compute_cortical_sdr2048(list(e.content),normalize=False)+.95*ro._compute_cortical_sdr2048(list(e.response_content),normalize=False)).clamp(max=1.2)
def imprint(ro,e):
    row=int(ReadoutBanks._imprint_ca3_pole(ro,e.q,list(e.content),list(e.response_content),e.gain))
    ro.register_episode_trace(row,list(e.response))
    return row
def link_replay(ro,assign,links):
    ro.w_ca3_episode_links={}
    for a,b in links:
        i,j=assign[a],assign[b]
        result=ro.link_sequential_ca3_poles(ro.w_ca3_attractors[i],ro.w_ca3_attractors[j])
        if i==j:
            if result is not None:raise UnsafeRevision('self link not rejected')
        elif result!=(i,j):raise UnsafeRevision('link row ambiguity')
def replay(events,links,seed):
    ro=new_readout(seed);assign={}
    for e in events:assign[e.eid]=imprint(ro,e)
    link_replay(ro,assign,links)
    return ro,assign

def validate_event(e,ro):
    if (not isinstance(e.eid,str) or not e.eid or not isinstance(e.q,torch.Tensor)
            or e.q.shape!=(64,) or e.q.dtype!=torch.float32 or e.q.device.type!='cpu'
            or not torch.isfinite(e.q).all() or abs(float(e.q.norm())-1)>2e-6
            or not math.isfinite(e.gain) or e.gain<=0 or not 1<=len(e.response)<=ro.max_pos):
        raise UnsafeRevision('unsupported source evidence')
    for ids in (e.original,e.cue_ids,e.content,e.response,e.response_content):
        if not isinstance(ids,tuple) or any(type(i) is not int or not 0<=i<2**31 for i in ids):
            raise UnsafeRevision('invalid token receipt')
    if not e.original or not e.cue_ids or not e.content:
        raise UnsafeRevision('missing sensory receipt')

@torch.no_grad()
def verify_ledger(ro,events,assign,links,expected_seal):
    if len(events)>=4096 or len(ro.w_ca3_attractors)>=4096:
        raise UnsafeRevision('capacity rule outside supported domain')
    if not events or len(set(e.eid for e in events))!=len(events) or set(assign)!=set(e.eid for e in events):
        raise UnsafeRevision('incomplete or duplicate event ledger')
    if seal(events,assign,links,ro)!=expected_seal:raise UnsafeRevision('receiver or receipt binding changed')
    if any(type(x) is not int or x<0 for x in assign.values()):raise UnsafeRevision('invalid row assignment')
    n=len(ro.w_ca3_attractors)
    if set(assign.values())!=set(range(n)):raise UnsafeRevision('unrepresented row')
    groups=defaultdict(list);count=0
    usage=torch.ones_like(ro.sdr_column_usage)
    for e in events:
        validate_event(e,ro)
        # Native selection depends on prefix of first-created physical rows.
        if count:
            values=ro.w_ca3_attractors[:count]@e.q;val,idx=torch.max(values,dim=0)
            expected=int(idx) if float(val)>=.985 else count
        else:expected=0
        if expected!=assign[e.eid]:raise UnsafeRevision('inconsistent native arrival ordering')
        if expected==count:
            if count>=n or not torch.equal(ro.w_ca3_attractors[count],e.q):raise UnsafeRevision('first cue differs')
            count+=1
        groups[expected].append(e)
        usage+=(support(ro,e)>0).float()*.25
    if count!=n or not torch.equal(usage,ro.sdr_column_usage):raise UnsafeRevision('usage evidence differs')
    for i,rs in groups.items():
        sdr=torch.stack([support(ro,e) for e in rs]).amax(0)
        if not torch.equal(sdr,ro.w_ca3_sdr[i]) or ro.w_ca3_salience[i].item()!=torch.tensor(max(e.gain for e in rs),dtype=torch.float32).item():
            raise UnsafeRevision('row aggregate evidence differs')
        unique=len({e.response for e in rs})==1
        trace=torch.full((ro.max_pos,),-1,dtype=torch.int32)
        length=len(rs[0].response) if unique else -1
        if unique:trace[:length]=torch.tensor(rs[0].response,dtype=torch.int32)
        if not torch.equal(trace,ro.w_episode_trace[i]) or ro.w_episode_trace_len[i].item()!=length:raise UnsafeRevision('trace aggregate differs')
    expected_links={}
    for a,b in links:
        if a not in assign or b not in assign:raise UnsafeRevision('missing link provenance')
        i,j=assign[a],assign[b]
        if i!=j:expected_links[i]=j
    if expected_links!=ro.w_ca3_episode_links:raise UnsafeRevision('link provenance differs')
    return groups

@torch.no_grad()
def stage_revision(ro,events,assign,links,expected_seal,revised,seed,*,repair_usage=True,expand=False,max_affected=None):
    """Returns staged readout/ownership; fail closed if separability not proved."""
    groups=verify_ledger(ro,events,assign,links,expected_seal)
    if [e.eid for e in events]!=[e.eid for e in revised]:raise UnsafeRevision('only aligned source revision supported')
    if len(revised)>=4096:raise UnsafeRevision('capacity rule outside domain')
    byid={e.eid:e for e in revised}
    changed=set()
    for e,new in zip(events,revised):
        validate_event(new,ro)
        if (e.eid,e.family,e.original,e.response,e.response_content,e.gain)!=(new.eid,new.family,new.original,new.response,new.response_content,new.gain):
            raise UnsafeRevision('revision may change sensory interpretation only')
        if record(e)!=record(new):changed.add(e.eid)
    if not changed:raise UnsafeRevision('empty revision')
    affected_rows={assign[eid] for eid in changed}
    rounds=[]
    while True:
        affected={e.eid for i in affected_rows for e in groups[i]} # closure over shared rows
        if max_affected is not None and len(affected)>max_affected:
            raise UnsafeRevision('revision dependency budget exceeded')
        removed=[e for e in events if e.eid in affected]
        rebuild=[e for e in revised if e.eid in affected]
        remaining=[e for e in events if e.eid not in affected]
        keep=[i for i in range(len(ro.w_ca3_attractors)) if i not in affected_rows]
        fresh,local=replay(rebuild,[],seed)
        # Disjointness must apply both ways: corrected event vs retained row,
        # and retained event vs newly created row, including later causal rivals.
        hit=set()
        if keep:
            retained=ro.w_ca3_attractors[keep]
            forward=torch.stack([e.q for e in rebuild])@retained.T
            reverse=torch.stack([e.q for e in remaining])@fresh.w_ca3_attractors.T
            fwd=float(forward.max());rev=float(reverse.max())
            hit.update(keep[j] for j in (forward>=.9849).any(0).nonzero().flatten().tolist())
            hit.update(assign[remaining[i].eid] for i in (reverse>=.9849).any(1).nonzero().flatten().tolist())
        else:fwd=rev=-1.
        rounds.append(dict(events=len(affected),rows=len(affected_rows),cross_max=[fwd,rev],new_rows=sorted(hit)))
        if not hit:break
        if not expand:raise UnsafeRevision('cross-partition candidate collision')
        if hit&affected_rows:raise UnsafeRevision('nonmonotone dependency closure')
        affected_rows.update(hit)
    staged=clone(ro,seed);mapping=staged.retain_ca3_poles(keep)
    offset=len(staged.w_ca3_attractors)
    for name in ROWS:setattr(staged,name,torch.cat([getattr(staged,name),getattr(fresh,name)],dim=0))
    usage=ro.sdr_column_usage.clone()
    if repair_usage:
        for e in removed:usage-=(support(ro,e)>0).float()*.25
    usage+=fresh.sdr_column_usage-1
    staged.sdr_column_usage=usage
    new_assign={e.eid:mapping[assign[e.eid]] for e in remaining}
    new_assign.update({eid:i+offset for eid,i in local.items()})
    first={}
    for i,e in enumerate(revised):first.setdefault(new_assign[e.eid],i)
    order=sorted(first,key=first.get)
    remap=staged.retain_ca3_poles(order)
    new_assign={eid:remap[i] for eid,i in new_assign.items()}
    link_replay(staged,new_assign,links)
    meta=dict(changed=len(changed),affected_events=len(affected),affected_rows=len(affected_rows),old_rows=len(ro.w_ca3_attractors),retained_rows=len(keep),new_rows=len(fresh.w_ca3_attractors),cross_max=[fwd,rev],kept_event_ids=[e.eid for e in remaining],rounds=rounds,replay_writes=sum(r["events"] for r in rounds))
    return staged,new_assign,meta
