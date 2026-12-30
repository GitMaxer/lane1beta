#!/usr/bin/env python3
"""Prospective complete typed source-frame origin reference (detached).

Only actual archived 03.3.7 source receipt spans / verified sensory axes.
Controlled prefix translations are new bytes, not historical physiology or
parser generalization. A complete independently observed source frame is
required; never rebase to the first qualified surviving slot.
"""
from __future__ import annotations
import argparse, hashlib, json
from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
from event_bound_field import reconstruct, codec64, require, sha
from prompts import axis, parse
from resonance import bind, Field
STATUSES=frozenset(("QUALIFIED","UNKNOWN","CONFLICT","INSUFFICIENT","NO_SOURCE"))
MAX_BYTES=4096
@dataclass(frozen=True)
class Slot:
    key:tuple
    start:int
    end:int
    raw:bytes
    status:str
    source_sha:str|None
@dataclass(frozen=True)
class CompleteFrame:
    raw:bytes
    slots:tuple
    complete_layout:tuple # supplied independent current source inventory
    evidence:str # archived source receipt, or explicit controlled translation
    def validate(self):
        require(type(self.raw)is bytes and 0<len(self.raw)<=MAX_BYTES and type(self.slots)is tuple and 1<=len(self.slots)<=64,"bounded complete typed frame")
        self.raw.decode("utf8","strict")
        require(type(self.evidence)is str and len(self.evidence)==64,"source scope digest")
        require(type(self.complete_layout)is tuple and self.complete_layout==tuple((s.key,s.start,s.end)for s in self.slots),"complete source inventory")
        end=-1
        for s in self.slots:
            require(type(s)is Slot and type(s.start)is int and type(s.end)is int and end<=s.start<s.end<=len(self.raw),"unique ordered literal spans")
            require(self.raw[s.start:s.end]==s.raw and s.status in STATUSES,"exact raw source span and declared status")
            s.raw.decode("utf8","strict")
            require((s.status=="QUALIFIED" and type(s.source_sha)is str and len(s.source_sha)==64)or(s.status!="QUALIFIED"and s.source_sha is None),"qualified direction only")
            end=s.end
        return self
def frame_from_archive(record,archive_sha):
    # This fixture has independently saved typed clause source/span receipts
    # and parses *original* known protocol only. No parsing translated text.
    text=record["prompt"];raw=text.encode("utf8");clauses=parse(text)
    require(len(clauses)==len(record["sources"]),"complete original source inventory")
    slots=[]
    for c,r in zip(clauses,record["sources"],strict=True):
        require(list(c.key)==r["slot"]and [c.start,c.end]==r["span"],"archived exact source byte span")
        slots.append(Slot(tuple(c.key),c.start,c.end,raw[c.start:c.end],r["status"],r["source"]if r["status"]=="QUALIFIED"else None))
    proof=hashlib.sha256((archive_sha+record["block"]+record["key"]).encode()).hexdigest()
    return CompleteFrame(raw,tuple(slots),tuple((s.key,s.start,s.end)for s in slots),proof).validate()
def translate(frame,prefix):
    """Explicit controlled raw-byte wrapper addition, preserve all typed slots."""
    frame.validate();require(type(prefix)is bytes,"literal wrapper")
    prefix.decode("utf8","strict")
    n=len(prefix);raw=prefix+frame.raw
    slots=tuple(replace(s,start=s.start+n,end=s.end+n)for s in frame.slots)
    proof=hashlib.sha256(frame.evidence.encode()+prefix).hexdigest()
    return CompleteFrame(raw,slots,tuple((s.key,s.start,s.end)for s in slots),proof).validate()
def pulses(frame,vectors,relative):
    frame.validate()
    origin=frame.slots[0].start if relative else 0
    values=[]
    for s in frame.slots:
        if s.status!="QUALIFIED":continue
        require(s.key in vectors and sha(vectors[s.key])==s.source_sha,"exact observed source sensory direction")
        values.append((s.start-origin,vectors[s.key]))
    return tuple(values)
def carrier(frame,vectors,relative):
    return bind(pulses(frame,vectors,relative))
def read(frame,vectors,relative):
    v,w=carrier(frame,vectors,relative)
    eligible=[x for _,x in pulses(frame,vectors,True)]
    m=np.sum(eligible,axis=0) if eligible else np.eye(64)[63]
    m=m/np.linalg.norm(m)
    f=Field(v,w);y,h,r=f.read(m)
    return dict(v=sha(v),w=sha(w),gain=r["gain"],peak=r["peak"],encoded=sha(codec64(y)),read=sha(y),cos=float(y@m))
def fixture():
    x,y=np.eye(64)[:2]
    raw=b"A at 0; B at 8.";ss=(Slot(("A",),0,1,b"A","QUALIFIED",sha(x)),Slot(("B",),8,9,b"B","QUALIFIED",sha(y)))
    f=CompleteFrame(raw,ss,tuple((s.key,s.start,s.end)for s in ss),"f"*64).validate()
    vectors={("A",):x,("B",):y}
    for prefix in (b"",b" "*64,"é界".encode()*60):
        q=translate(f,prefix)
        for a,b in zip(carrier(f,vectors,False),carrier(q,vectors,True)):require(np.array_equal(a,b),"relative translated exact")
    # Omitting the earlier denied occurrence is not permitted.
    g=replace(f,slots=(replace(ss[0],status="UNKNOWN",source_sha=None),ss[1]))
    bad=replace(g,slots=g.slots[1:])
    try:bad.validate()
    except ValueError:pass
    else:raise AssertionError("incomplete frame accepted")
    require(pulses(g,vectors,True)[0][0]==8,"unknown earlier source does not rebase")
    try:bind([(0,x),(64,y)])
    except ValueError:pass
    else:raise AssertionError("source collision accepted")
    return "PASS"
def audit(root,assets,pins,receipts):
    result=[]
    for cohort in receipts:
        seed=cohort["seed"];dictionary=reconstruct(root,assets,seed,pins[str(seed)])
        vectors={}
        for c in [parse(r["prompt"])for r in cohort["rows"]]:
            for s in c:
                if s.place in ("North","South"):
                    vectors[s.key]=axis(s,dictionary.__getitem__)
        rows=[];sample_denied=0
        # Prospectively fixed byte lengths; UTF-8 test shifts by exact bytes,
        # not characters. New wrappers are neutral controlled padding only.
        prefixes=(b"",b" "*16,b" "*64,b" "*256,b" "*1024,"é界".encode()*64)
        for rr in cohort["rows"]:
            f=frame_from_archive(rr,cohort["archive_sha256"])
            original=read(f,vectors,False)
            require(read(f,vectors,True)==original,"original zero-origin exact")
            row=dict(block=rr["block"],key=rr["key"],eligible=sum(s.status=="QUALIFIED"for s in f.slots),original=original,translated=[])
            for prefix in prefixes:
                q=translate(f,prefix)
                rel=read(q,vectors,True);stock=read(q,vectors,False)
                require(rel==original,"relative exact source/read/codec under translation")
                row["translated"].append(dict(bytes=len(prefix),stock=stock,relative=rel,raw_sha256=hashlib.sha256(q.raw).hexdigest()))
            if len(f.slots)==2 and all(s.status=="QUALIFIED"for s in f.slots):
                # Experimental absence of first source, NOT historical fact
                # revocation. Keep the complete source layout fixed.
                g=replace(f,slots=(replace(f.slots[0],status="UNKNOWN",source_sha=None),f.slots[1]))
                wanted=read(g,vectors,True)
                shifted=translate(g,b" "*256)
                require(read(shifted,vectors,True)==wanted,"incomplete but known typed source layout")
                # Explicit unsafe negative: dropping the initial unknown
                # slot then re-minting a complete inventory is NOT allowed by
                # the trusted fixture. Compare math only, not a qualification.
                rebased=Field(*bind([(0,vectors[g.slots[1].key])]))
                unsafe=rebased.read(vectors[g.slots[1].key])[2]
                row["missing_first_control"]={"fixed":wanted,"unsafe_first_eligible_gain":unsafe["gain"],"unsafe_first_eligible_peak":unsafe["peak"],"synthetic_withholding":True}
                sample_denied+=1
            rows.append(row)
        result.append(dict(seed=seed,archive_sha256=cohort["archive_sha256"],n=len(rows),missing_first_controls=sample_denied,rows=rows))
    return dict(fixture=fixture(),cohorts=result,execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--source-pins",type=Path,required=True);p.add_argument("--receipts",type=Path,required=True)
    a=p.parse_args();print(json.dumps(audit(a.root,a.assets,json.loads(a.source_pins.read_text()),json.loads(a.receipts.read_text())),sort_keys=True,allow_nan=False))
if __name__=="__main__":main()
