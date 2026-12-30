#!/usr/bin/env python3
"""Detached, source-qualified phase field experiment.

Actual archived 03.3.7 teacher event availability masks + exact reconstructed
public sensory source directions. The mixture/codec feedback is NEW controlled
component data, NOT historical native hidden state or a biological counterfactual.
No output IDs, target scores, learned CA3 poles, owner or checkpoint used.
"""
from __future__ import annotations
import argparse, hashlib, json, math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import design
from prompts import axis, parse, unit
from resonance import Field, bind

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(x):
    return hashlib.sha256(np.asarray(x,dtype="<f4").tobytes()).hexdigest()
def git_blob(path):
    b=path.read_bytes()
    return hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()
SOURCE_PINS={
"ziwago/core/sdr.py":"6782999f5f744400723de44b623ab90fbf7c9771",
"ziwago/app/tokenizer.py":"daad7da10956431bb67695680883ee902718daed",
"ziwago/cortex/genesis_engine.py":"8fa6574fc61623eccd3bcce26ae17014b5e6f30e",
"ziwago/organism/flat.py":"7d4d69a8e5e44d7882ed2fc177b017af73b5f449"}
ASSET_PINS={"vocab.json":"196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783","merges.txt":"1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"}
@dataclass(frozen=True)
class Event:
    """Trusted archive projection, not a proof of arbitrary caller claims."""
    key:tuple
    event:bool
    ticks:int
    skip:str|None
def event_valid(e):
    require(type(e)is Event and type(e.key)is tuple and len(e.key)==4 and
            type(e.event)is bool and type(e.ticks)is int and e.ticks>=0,
            "typed event receipt")
    require((e.event and e.ticks>0 and e.skip is None) or
            (not e.event and e.ticks==0 and e.skip=="no_mesh_winner_event"),
            "actual writer admission metadata")
class EventBoundField:
    """One bounded component, explicit observed read and native event gate.
    No activity inference from a supplied encoded vector alone. A denied
    writer discards only pending read; the dynamic field stays unchanged.
    Caller must authenticate each native observation, owner and scope."""
    def __init__(self,v,w,scope,inventory):
        require(type(scope)is tuple and len(scope)==3 and type(inventory)is tuple and
                1<=len(inventory)<=3,"one source case")
        for i,e in enumerate(inventory):
            event_valid(e);require(e.key==(*scope,i),"exact consecutive event inventory")
        self.field=Field(v,w);self.scope=scope;self.inventory=inventory
        self.next=0;self.pending=None;self.consumed=0
    def read(self,mixed):
        require(self.pending is None and self.next<len(self.inventory),"bounded read")
        e=self.inventory[self.next]
        val=self.field.read(mixed)
        self.pending=e;return val
    def settle(self,event,feedback):
        event_valid(event)
        require(self.pending is event and event is self.inventory[self.next],
                "foreign, copied, duplicate or stale event")
        if event.event:
            credit=self.field.commit(feedback)
            status="applied"
        else:
            # Never fabricate a physical completion or decay on eventless row.
            require(self.field.pending is not None,"missing pending field")
            self.field.pending=None
            credit=None;status="unavailable"
        self.pending=None;self.next+=1;self.consumed+=int(event.event)
        return status,credit

def codec64(x):
    """Same current native fixed TTFS codec configuration, separate component."""
    from ziwago.cortex.genesis_engine import ThetaGammaSpikingPhaseMultiplexer
    c=ThetaGammaSpikingPhaseMultiplexer(n_gamma_slots=1,bins_per_gamma=81)
    name=c.ROLE_SLOT_NAMES[0]
    t=torch.tensor(x,dtype=torch.float32)
    raster,_=c.encode_roles_into_theta_spike_train({name:t})
    d,r=c.decode_roles_from_theta_spike_train(raster,return_report=True)
    require(r["available_neurons"]==64 and int(raster.count_nonzero())==64,"exact codec event inventory")
    return F.normalize(d[name].to(t),dim=0).double().numpy()
def reconstruct(root,assets,seed,pins):
    for path,h in SOURCE_PINS.items():require(git_blob(root/path)==h,"exact runtime source "+path)
    for name,h in ASSET_PINS.items():require(hashlib.sha256((assets/name).read_bytes()).hexdigest()==h,"exact public BPE "+name)
    from ziwago.core.sdr import CompositionalVSABPEEncoder
    from ziwago.app.tokenizer import _GPT2_PAT,_bpe_encode_piece,_init_bpe_worker,_worker_bpe_state
    _init_bpe_worker(str(assets/"vocab.json"),str(assets/"merges.txt"))
    enc=CompositionalVSABPEEncoder(str(assets/"vocab.json"),str(assets/"merges.txt"),seed=seed)
    def getids(text):
        vocab,merges,cache=_worker_bpe_state()
        return [u for x in _GPT2_PAT.findall(" "+text) for u in _bpe_encode_piece(x,vocab,merges,cache)]
    dictionary={w:unit(np.mean([tuple(enc.project_token_to_cortex(t).detach().cpu().double().flatten().tolist()) for t in getids(w)],axis=0)) for w in pins["init"]}
    require(all(sha(dictionary[w])==h for w,h in pins["init"].items()),"exact archived sensory identity SHA")
    for p in (design.single(i,r,2).prompt for i in range(4) for r in range(2)):
        c,=parse(p);a=axis(c,dictionary.__getitem__)
        require(sha(a)==pins["axis"]["|".join(c.key)],"exact archived source-axis SHA")
    return dictionary
def source_probe(prompt,dictionary):
    clauses=parse(prompt)
    require(all(c.role in ("giver","receiver","silence") for c in clauses),"declared source only")
    pulses=[(c.start,axis(c,dictionary.__getitem__)) for c in clauses if c.role!="silence"]
    # Fixed mixture from the *current* observed source directions rather than
    # a missing historical cortical mixture; silence uses a deterministic
    # independent unit axis, never a learned pause or answer direction.
    m=unit(sum((v for _,v in pulses),np.zeros(64))) if pulses else np.eye(64)[63]
    return pulses,m
def run_case(prompt,dictionary,scope,events):
    pulses,m=source_probe(prompt,dictionary)
    require(pulses,"teacher source")
    v,w=bind(pulses);stock=Field(v,w);gated=EventBoundField(v,w,scope,events)
    rows=[];diverged=False;eventless_seen=False
    for i,e in enumerate(events):
        x,h,s=stock.read(m);y,j,t=gated.read(m)
        delta=float(np.linalg.norm(x-y));dstate=float(np.linalg.norm(stock.a-gated.field.a))
        if not eventless_seen:require(delta==0. and dstate==0.,"eventful-only exact parity before first denied")
        rawfeedback=codec64(x);newfeedback=codec64(y)
        before=gated.field.a.copy();prev=gated.field.previous.copy()
        if i+1<len(events):
            stock.commit(rawfeedback)
            status,credit=gated.settle(e,newfeedback)
            if not e.event:
                eventless_seen=True
                require(np.array_equal(before,gated.field.a) and np.array_equal(prev,gated.field.previous),"eventless field mutation")
            row=dict(pos=i,event=e.event,admission=status,stock_peak=s["peak"],candidate_peak=t["peak"],
                     stock_gain=s["gain"],candidate_gain=t["gain"],angle=float(math.acos(np.clip(x@y,-1.,1.))),
                     state_delta_before=dstate,delta_after=float(np.linalg.norm(stock.a-gated.field.a)),
                     candidate_state_unchanged=bool(np.array_equal(before,gated.field.a)),source_count=len(pulses))
        else:
            row=dict(pos=i,event=e.event,admission="terminal_not_settled",stock_peak=s["peak"],candidate_peak=t["peak"],
                     stock_gain=s["gain"],candidate_gain=t["gain"],angle=float(math.acos(np.clip(x@y,-1.,1.))),
                     state_delta_before=dstate,source_count=len(pulses))
        diverged|=delta>1e-8
        rows.append(row)
    return rows,diverged
def clock_case(prompt,dictionary):
    pulses,m=source_probe(prompt,dictionary);v,w=bind(pulses);result={}
    for mode in ("local","clock","global","zero_feedback"):
        f=Field(v,w);rows=[]
        # Direction orthogonal to all admitted source vectors: controlled
        # counterfactual feedback with no admitted source support.
        if pulses:
            Q=np.stack([x for _,x in pulses]);z=np.eye(64)[63]
            z=unit(z-Q.T@np.linalg.pinv(Q@Q.T)@(Q@z))
        else:z=np.eye(64)[0]
        for j in range(4):
            x,h,diag=f.read(m)
            d=dict(diag,read_cos=float(x@m),source_cos=[float(x@q)for _,q in pulses])
            feedback=z if mode=="zero_feedback" else codec64(x)
            d["credit"]=f.commit(feedback,"local"if mode=="zero_feedback" else mode)
            rows.append(d)
        result[mode]=rows
    return dict(prompt=prompt,count=len(pulses),rows=result)
def verify_fixture():
    v,w=bind([(0,np.eye(64)[0])]);scope=("test",1,0)
    e=Event((*scope,0),False,0,"no_mesh_winner_event")
    f=EventBoundField(v,w,scope,(e,))
    a=f.field.a.copy();f.read(np.eye(64)[2])
    forged=Event(e.key,e.event,e.ticks,e.skip)
    try:f.settle(forged,np.eye(64)[0])
    except ValueError:pass
    else:raise AssertionError("copied receipt")
    require(f.settle(e,np.eye(64)[0])==("unavailable",None) and np.array_equal(a,f.field.a),"eventless exact")
    try:f.settle(e,np.eye(64)[0])
    except ValueError:pass
    else:raise AssertionError("replay receipt")
    return "PASS"
def audit(root,assets,source_pins,mask):
    name=mask["owner"];seed=int(name.split("-")[0]);dictionary=reconstruct(root,assets,seed,source_pins[str(seed)])
    exact=0;cases=0;records=[];contrasts=[]
    for wave in mask["recs"]:
        items=design.lessons(wave["wave"])
        require([t.key for t in items]==wave["tasks"],"exact teacher case inventory")
        for i,t in enumerate(items):
            # Exclude original visible-answer echo controls from the new
            # absent-answer source-only experiment (no substitution).
            if t.key.startswith("echo."):continue
            scope=(name,wave["wave"],i)
            events=tuple(Event((*scope,r["pos"]),r["event"],r["ticks"],r["skip"]) for r in wave["rows"] if r["task"]==i)
            require(len(events) in (2,3),"bounded event inventory")
            # Deliberately never inspect t.answer; event count comes only
            # from already observed teacher receipts.
            rr,changed=run_case(t.prompt,dictionary,scope,events)
            exact+=int(not changed);cases+=1
            records.append(dict(wave=wave["wave"],task=t.key,rows=rr,changed=changed))
    seen=[r for c in records for r in c["rows"]]
    n=sum(r["admission"]=="unavailable"for r in seen)
    affected=sum(r["state_delta_before"]>1e-8 for r in seen)
    actual=[r for r in seen if r["admission"]=="unavailable"]
    require(all(r["candidate_state_unchanged"]for r in actual),"all eventless exact")
    # Single/double prompts from *known current source role observations*,
    # including withheld wrapper/order. No target IDs or expected outputs.
    for i in range(4):
        for r in range(2):
            contrasts.extend([clock_case(design.single(i,r,2).prompt,dictionary),
                              clock_case(design.pair(i,r,2).prompt,dictionary)])
    return dict(owner=name,archive_sha256=mask["archive_sha256"],source_pins=source_pins[str(seed)],teacher_cases=cases,
        teacher_rows=len(seen),denied_prior=n,affected_subsequent_rows=affected,identical_cases=exact,
        eventless_max_state_delta=max((r["delta_after"]for r in actual),default=0.),
        actual_source_only_clock_controls=contrasts,records=records,execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--source-pins",type=Path,required=True);p.add_argument("--mask",type=Path,required=True);p.add_argument("--full",action="store_true");a=p.parse_args()
    torch.set_num_threads(1);out=audit(a.root,a.assets,json.loads(a.source_pins.read_text()),json.loads(a.mask.read_text()))
    out["fixture"]=verify_fixture()
    if not a.full:out.pop("records");out.pop("actual_source_only_clock_controls")
    print(json.dumps(out,sort_keys=True,allow_nan=False))
if __name__=="__main__":main()
