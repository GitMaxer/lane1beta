"""Frozen V4 source-only adapter for prospective native crossed reads.

No teacher helper used here. Both participants' identity refs, literal role,
A/B properties, context and path are exact raw-byte observations. Source split
is evidence assignment only. V4 declared grammar is not autonomous semantics.
"""
from __future__ import annotations
import dataclasses,hashlib,itertools
import numpy as np
import crossed_panel as v4
import native_adapter as pre
from typed_geometry import TypedAtlas64
Source=v4.Source
parse=v4.parse
ANGLE=pre.ANGLE

def observations(src):
    frame=parse(src.raw)
    pre.require(frame is not None,"actual V4 source grammar")
    return frame,v4.observations(src)

def certified_bits():
    # Prospective geometry-only search over V4 star/foldover rows. Choose
    # lexicographically lowest 20-row balanced subset with two exact pairs
    # per factor per group. No physical outcomes or teacher scorer used.
    raw=v4.star();pairs=[(x,tuple(1-b for b in x))for x in raw if x<tuple(1-b for b in x)]
    choices=[]
    for subset in itertools.combinations(pairs,10):
        rows=tuple(sorted(x for z in subset for x in z))
        ctr=[sum(x[0]==a and x[3]==b for x in rows)for a in (0,1)for b in (0,1)]
        if ctr!=[5]*4:continue
        n=[sum(sum(a!=b for a,b in zip(x,y))==1 and x[i]!=y[i]for j,x in enumerate(rows)for y in rows[:j])for i in range(7)]
        if min(n)>=2:choices.append(rows)
    pre.require(choices,"no certified compact foldover")
    return min(choices)

def compact(phase):
    rows=tuple(v4.source(g,bits,phase)for g in range(6)for bits in certified_bits())
    cert=v4.certificate(rows)
    pre.require(all(r["rows"]==40 and r["groups"]==2 and all(v["disjoint_pairs"]>=4 and v["independent_groups"]>=2 for v in r["pair_coverage"].values())and all(n==20 for n in r["bit_high_counts"].values())for r in cert["splits"].values()),"actual exact V4 factor coverage")
    return rows,cert

def make_atlas(first_phase,seed=3461,rows=None):
    rows=tuple(v4.inventory(first_phase)if rows is None else rows)
    atlas=TypedAtlas64(seed=seed,angle=ANGLE);e=[]
    for src in rows:
        if src.split not in ("fit","cal"):continue
        for o in v4.observations(src):
            atlas.observe(o,split=src.split);e.append(dict(source=src.source_id,split=src.split,raw_sha=src.digest,observation=o.receipt_sha()))
    report=atlas.fit()
    count={s:len({r["source"]for r in e if r["split"]==s})for s in ("fit","cal")}
    pre.require(report["fit_sources"]==count["fit"] and report["cal_sources"]==count["cal"] and report["fit_rows"]==2*count["fit"] and report["cal_rows"]==2*count["cal"] and report["fit_cal_source_disjoint"],"source-group fit/cal count and no held admission")
    return atlas,dict(summary=report,source_receipts=e,snapshot=atlas.bridge_snapshot())

def direction(atlas,source,mode):
    frame,os=observations(source)
    variant="adaptive"if mode in("sham","post_adaptive","post_sham")else mode
    receipts=[atlas.encode(o,base_query=None,variant=variant)for o in os]
    pre.require(len({r.model_sha for r in receipts})==1,"one frozen atlas")
    x,y=[np.asarray(z.typed,dtype=np.float64)for z in receipts]
    perm,sign=pre._binder();d=x+y[perm]*sign;n=float(np.linalg.norm(d));pre.require(n>1e-10 and np.isfinite(d).all(),"nondegenerate actual joint direction")
    return d/n,dict(source=source.source_id,raw_sha=source.digest,template=frame.template,mode=mode,role_parser="V4_both_literal_participants_no_teacher_selection",
      identities=[dict(span=[o.identity.start,o.identity.end],literal=o.identity.text(o.raw),role_span=[o.role.start,o.role.end],role_literal=o.role.text(o.raw),observation=o.receipt_sha())for o in os],
      receipts=[dict(digest=r.digest,typed_sha=pre.sha(r.typed_bytes),model_sha=r.model_sha,known=bool(r.identity_known),variant=r.variant)for r in receipts],
      model_sha=receipts[0].model_sha,joint_direction=pre.array_receipt(d/n))

def bpe_witness(core,source):
    from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
    ids=tuple(core.encode_text(source.prompt));pre.require(ids and all(type(t)is int and t>=0 for t in ids),"actual public source BPE")
    pieces=[bytes(_GPT2_BYTE_DECODER[c]for c in core._id_to_token_raw[t])for t in ids]
    pre.require(b"".join(pieces)==b" "+source.raw,"exact source BPE/bytes")
    f=parse(source.raw)
    if f is None:return list(ids),[]
    intervals=[];n=0
    for i,b in enumerate(pieces):intervals.append((n,n+len(b),i,ids[i]));n+=len(b)
    spans={ (x.start,x.end):x for x in (f.situation,f.question,f.query_marker,*f.path,*[x for p in f.participants for x in(p.name,p.identity,p.measurement,p.kind,p.texture,p.role_marker)]) }
    w=[]
    for sp in sorted(spans.values(),key=lambda z:(z.start,z.end)):
        hit=[(i,t)for a,b,i,t in intervals if a<sp.end+1 and b>sp.start+1];pre.require(hit,"exact raw span not BPE covered")
        w.append(dict(span=[sp.start,sp.end],literal=sp.text(source.raw),actual_bpe_sites=[i for i,t in hit],actual_ids=[t for i,t in hit]))
    return list(ids),w
