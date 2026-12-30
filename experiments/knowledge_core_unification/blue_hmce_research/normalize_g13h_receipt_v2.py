"""Mechanical live-container normalization only. No source/motor/physical API."""
from source_protocol_common import canonical,require
MARKER='receipt-only normalize three native proposed/forwarded SHA pairs to JSON list containers'
def hex64(x):return type(x)is str and len(x)==64 and all(c in '0123456789abcdef'for c in x)

def normalize_receipt(r):
    require(type(r)is dict and type(r.get('stage'))is str,'exact native receipt mapping')
    if r['stage']!='G13H_factorial_receipt':return r
    rows=r['original_and_forwarded'];require(type(rows)is list and len(rows)==3 and all(type(z)in (tuple,list)and len(z)==2 and all(hex64(h)for h in z)for z in rows),'exact three proposed/forwarded SHA pairs, no foreign or malformed payload')
    out=dict(r,original_and_forwarded=[list(z)for z in rows]);require(canonical(out)==canonical(r),'receipt normalization must preserve all canonical bytes/content');return out

def normalized_motor_sink(sink):
    require(callable(sink),'explicit native receipt sink')
    def emit(r):return sink(normalize_receipt(r))
    return emit
