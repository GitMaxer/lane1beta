"""Align source-trained scope envelopes to the exact pinned GPT-2 BPE bytes."""
from hashlib import sha256
from span_scope import ScopeAtlas

def bind_scope(atlas,raw,bpe,actual_ids):
    if type(atlas) is not ScopeAtlas:raise TypeError("scope owner")
    if type(actual_ids) is not tuple or actual_ids!=bpe.encode(raw):
        raise ValueError("actual input BPE differs from source bytes")
    pieces=[bytes(bpe.mod._GPT2_BYTE_DECODER[c] for c in bpe.inv[t]) for t in actual_ids]
    whole=b"".join(pieces)
    if whole!=b" "+raw:raise ValueError("input BPE not exact reversible source bytes")
    starts=[];i=0
    for t,p in zip(actual_ids,pieces):starts.append((i,i+len(p),t));i+=len(p)
    result=atlas.compile(raw)
    spans=[]
    for s in result["spans"]:
        a,b=s.content_start+1,s.content_end+1
        overlaps=[]
        for i,j,t in starts:
            if i<b and j>a:
                overlaps.append(dict(token=t,token_bytes=(i,j),content_bytes=(max(a,i),min(b,j))))
        if not overlaps or b"".join(whole[r["content_bytes"][0]:r["content_bytes"][1]] for r in overlaps)!=raw[s.content_start:s.content_end]:
            raise RuntimeError("lost byte-level coverage")
        spans.append(dict(kind=s.kind,scope_start=s.start,scope_end=s.end,content_start=s.content_start,content_end=s.content_end,
                          parent_start=s.parent_start,token_intersections=overlaps,
                          exact_token_boundaries=overlaps[0]["token_bytes"][0]==a and overlaps[-1]["token_bytes"][1]==b))
    return dict(status=result["status"],raw_sha256=sha256(raw).hexdigest(),scope_pin=atlas.pin,
                token_ids=actual_ids,spans=spans,authority=False,execution_permitted=False)
