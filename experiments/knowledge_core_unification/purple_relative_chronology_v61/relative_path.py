"""Read-only relative source/clock trace diagnostics, not semantic inference.

Occurrence identity is exact semantic-key SHA plus current native pole SHA and
captured physical tick. Explicit zero controls are not source events. Repeated
physical presentations are retained; duplicate receipt ticks are rejected.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,json,re
from collections import Counter
import math
HEX=re.compile(r'^[0-9a-f]{64}$')
def require(x,m):
    if not x:raise RuntimeError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def h(x):return sha(canon(x))
# Constructed physical path, base two genuine events preserved, exactly one extra.
ARMS={
'AAB':('AB',1,'A'),'ABA':('AB',2,'A'),'BAA':('BA',2,'A'),
'ABB':('AB',2,'B'),'BAB':('BA',2,'B'),'BBA':('BA',1,'B'),
'0AB':('AB',0,'0'),'A0B':('AB',1,'0'),'AB0':('AB',2,'0'),
'0BA':('BA',0,'0'),'B0A':('BA',1,'0'),'BA0':('BA',2,'0'),
}
FAMILIES=(('AAB','ABA','BAA'),('ABB','BAB','BBA'),('0AB','A0B','AB0'),('0BA','B0A','BA0'))
def arm_plan(arm):
    require(arm in ARMS,'known predeclared path arm')
    order,i,extra=ARMS[arm]
    require(order[:i]+extra+order[i:]==arm,'internal arm construction')
    return order,i,extra

@dataclass(frozen=True)
class Frame:
    tick:int
    kind:str
    identity:str|None
    input_sha:str
    role:str|None=None
    def validate(self):
        require(type(self.tick)is int and self.tick>=0 and self.kind in ('source','motor','zero_control'),'frame tick/kind')
        require(type(self.input_sha)is str and HEX.fullmatch(self.input_sha),'exact input witness SHA')
        if self.kind=='zero_control':
            require(self.identity is None and self.role is None,'zero-control not a source occurrence')
        else:
            require(type(self.identity)is str and HEX.fullmatch(self.identity) and self.role in ('A','B'),'explicit observed source identity')

def descriptors(frames,boundary_tick,*,source_sha,authority):
    """Boundary explicitly observed; do not infer missing prep onset from first receipt."""
    require(authority is True,'no current observed source authority')
    require(type(boundary_tick)is int and boundary_tick>=0 and type(source_sha)is str and HEX.fullmatch(source_sha),'explicit observed boundary/source')
    require(type(frames)is tuple and 3<=len(frames)<=32,'bounded trajectory')
    for f in frames:
        require(type(f)is Frame,'frame type');f.validate()
    require([f.tick for f in frames]==list(range(boundary_tick+1,boundary_tick+1+len(frames))),'missing/duplicate/out-of-order receipt tick')
    require(frames[-1].kind=='motor' and all(f.kind!='motor' for f in frames[:-1]),'exact trailing derived motor')
    source=[f for f in frames if f.kind=='source'];require(len(source)>=2,'two genuine observed events')
    rolemap={}
    for f in source:
        v=(f.identity,f.input_sha)
        require(f.role not in rolemap or rolemap[f.role]==v,'source identity changed within trajectory')
        rolemap[f.role]=v
    require(set(rolemap)=={'A','B'} and rolemap['A'][0]!=rolemap['B'][0] and rolemap['A'][1]!=rolemap['B'][1],'two genuine distinct source event objects')
    require(frames[-1].identity==rolemap[frames[-1].role][0],'motor from genuine event identity')
    def term(f):return [f.kind,f.identity,f.input_sha,f.role]
    raw=[[*term(f),f.tick]for f in frames]
    rel=[[*term(f),f.tick-boundary_tick]for f in frames]
    event=[term(f)for f in frames if f.kind!='zero_control']
    bag=sorted(Counter(tuple(x)for x in event).items(),key=lambda x:canon(x[0]))
    lag=[(a.identity,b.identity,b.tick-a.tick)for a,b in zip(source,source[1:])]
    # Exclude raw full source SHA from path comparison to allow comparing opposite
    # literal forms with identical observed physical package. Bind separately.
    return dict(boundary_tick=boundary_tick,source_sha=source_sha,
                absolute_sha=h(raw),relative_clock_sha=h(rel),relative_event_sha=h(event),
                bag_sha=h(bag),source_receipt_sha=h([source_sha,rel]),
                relative_lag_sha=h(lag),event_count=len(source),prep_ticks=len(frames),
                zero_controls=sum(f.kind=='zero_control'for f in frames),
                role_path=''.join(f.role if f.kind=='source' else '0' for f in frames[:-1]),
                motor_role=frames[-1].role)
