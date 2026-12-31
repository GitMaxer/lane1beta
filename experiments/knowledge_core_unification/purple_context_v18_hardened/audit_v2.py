"""P18 v2 detached receipt comparison. Never reinterpret historical P18 raw.

Explicit subset vs all-declared-field evidence, exact native tick/read join,
and stop at first observed input or prior-history divergence.
"""
from probe_v2 import SCOPES,SUBSET,DECLARED,MODES,require
import re
PROVENANCE={"p18_commit":"33f84bb489c1e6318e7bed018c9db2fba80b7736",
 "p18_audit_sha256":"4271516eec95c8e7dad5b3d33e66c585dd2f0bf80f30ea26158ae8f448e75eeb"}
_HEX=re.compile(r"[0-9a-f]{64}")
def sha(x):return type(x) is str and bool(_HEX.fullmatch(x))
def exact_int(x):return type(x) is int
def frame_tuple(x):
    require(type(x) in (tuple,list) and len(x)==4 and exact_int(x[0]) and x[0]>0
            and all(sha(s) for s in x[1:]),"typed actual source tick receipt")
    return tuple(x)
def check_call(c):
    groups=c["groups"];reads=c["reads"]
    require(c["mode"] in MODES and len(groups)==len(reads) and 1<=len(groups)<=2,
            "token window/actual decoder read inventory")
    require(type(c["decisions"]) is list and len(c["decisions"])<=2
            and all(exact_int(x) and 0<=x<50257 for x in c["decisions"]),
            "bounded full-vocabulary commitments")
    scopes=set();all_ticks=[]
    for i,(g,r) in enumerate(zip(groups,reads)):
        require(1<=len(g)<=(2 if c["mode"]=="cap1" else 1),"recovery cap")
        require(g[0]["onset"] is True and all(w["onset"] is False for w in g[1:]),
                "one actual onset")
        previous=None;group_frames=[]
        for w in g:
            require(type(w["event"]) is bool and exact_int(w["ticks"]) and 1<=w["ticks"]<=16
                    and len(w["frames"])==w["ticks"] and w["frame_scope"] in SCOPES,
                    "typed observed presentation")
            subsets=[frame_tuple(x) for x in w["frames"]]
            ticks=[x[0] for x in subsets]
            require(ticks==list(range(ticks[0],ticks[0]+w["ticks"])),"noncontiguous native tick window")
            require(previous is None or ticks[0]==previous+1,"noncontiguous recovery attempts")
            previous=ticks[-1];scopes.add(w["frame_scope"]);group_frames.extend(subsets)
            require(exact_int(w["mesh_frames"]) and exact_int(w["source_masks"])
                    and 0<=w["source_masks"]<=w["mesh_frames"]<=w["ticks"]
                    and (not w["event"] or w["source_masks"]>0),"event observation coverage")
            if w["frame_scope"]==DECLARED:
                require(type(w["declared_frames"]) is list and len(w["declared_frames"])==w["ticks"]
                        and all(sha(x) for x in w["declared_frames"]),"complete declared-frame receipt")
            else:require(w["declared_frames"] is None,"subset scope cannot claim declared-frame coverage")
        require(all(w["source_masks"]>0 and not w["event"] for w in g[:-1]),
                "retry lacks observed silent native source")
        require([frame_tuple(x) for x in r["frames"]]==group_frames,
                "physical window/decoder read frame join mismatch")
        require(type(r["vocab"]) is int and r["vocab"]==50257 and all(sha(r["capture"][k]) for k in ("encoded","mixed","before"))
                and sha(r["read"]) and sha(r["logits"]),"actual native full-vocabulary read receipt")
        require(type(r["prefix"]) is list and len(r["prefix"])==i
                and r["prefix"]==c["decisions"][:i],"committed prefix mismatch")
        all_ticks.extend(x[0] for x in group_frames)
    require(len(scopes)==1,"one declared coverage mode per call")
    require(all(x<y for x,y in zip(all_ticks,all_ticks[1:])),"reordered token presentation ticks")
    outside=[frame_tuple(x) for x in c["outside"]]
    require(all(x[0]<y[0] for x,y in zip(outside,outside[1:])),"reordered outside presentation ticks")
    all_ticks+= [x[0] for x in outside]
    require(exact_int(c["ticks"]) and len(all_ticks)==c["ticks"] and len(set(all_ticks))==len(all_ticks)
            and sorted(all_ticks)==list(range(min(all_ticks),max(all_ticks)+1)),"whole call tick coverage")
    require(exact_int(c["extra"]) and exact_int(c["extra_ticks"])
            and c["extra"]==sum(len(g)-1 for g in groups)
            and c["extra_ticks"]==sum(w["ticks"] for g in groups for w in g[1:]),
            "actual recovery resource accounting")
    require(type(c["exact"]) is bool and type(c["first"]) is bool and type(c["eventful"]) is bool
            and type(c["eos"]) is bool and (not c["exact"] or c["first"] and c["eventful"] and c["eos"]),
            "native free result and learned STOP evidence")
    return next(iter(scopes))

def _same_window(x,y,scope):
    return (x["ticks"]==y["ticks"] and [frame_tuple(f) for f in x["frames"]]==[frame_tuple(f) for f in y["frames"]]
            and x["source_masks"]==y["source_masks"] and x["mesh_frames"]==y["mesh_frames"]
            and x["event"]==y["event"] and
            (scope!=DECLARED or x["declared_frames"]==y["declared_frames"]))

def comparison(a,b):
    scope=check_call(a);other=check_call(b)
    require(a["key"]==b["key"] and a["before"]==b["before"],"unmatched source/entry owner")
    out=dict(frame_scope=scope,eligible=0,subset_frame_equal=0,
             declared_frame_equal=0 if scope==DECLARED else None,
             whole_read_equal=0,whole_scores_equal=0,event_equal=0,
             eventless_source_observed=0,missing_source_masks=0,
             input_divergent=0,stop="complete_matched_prefix")
    if scope!=other:
        out["stop"]="incompatible_frame_evidence_scope";return out
    if [frame_tuple(x) for x in a["outside"]]!=[frame_tuple(x) for x in b["outside"]]:
        out["stop"]="different_outside_present_ticks";return out
    for ga,gb,ra,rb in zip(a["groups"],b["groups"],a["reads"],b["reads"]):
        if ra["prefix"]!=rb["prefix"]:
            out["stop"]="different_committed_prefix";break
        # The current input must match BEFORE any window comparison. A
        # later coincidentally equal read or score cannot authorize the next
        # prefix if the observed source input or earlier physical path differed.
        if any(ra["capture"][k]!=rb["capture"][k] for k in ("encoded","mixed","before")):
            out["input_divergent"]+=1;out["stop"]="different_observed_input";break
        x,y=ga[0],gb[0];out["eligible"]+=1
        out["subset_frame_equal"]+=([frame_tuple(f) for f in x["frames"]]==[frame_tuple(f) for f in y["frames"]])
        if scope==DECLARED:out["declared_frame_equal"]+=x["declared_frames"]==y["declared_frames"]
        out["whole_read_equal"]+=ra["read"]==rb["read"]
        out["whole_scores_equal"]+=ra["logits"]==rb["logits"]
        out["event_equal"]+=(x["event"],x["source_masks"],x["mesh_frames"])==(y["event"],y["source_masks"],y["mesh_frames"])
        out["eventless_source_observed"]+=x["source_masks"]>0 and not x["event"]
        out["missing_source_masks"]+=x["source_masks"]==0
        if not (len(ga)==len(gb) and all(_same_window(u,v,scope)for u,v in zip(ga,gb))
                and ra["read"]==rb["read"] and ra["logits"]==rb["logits"]):
            out["stop"]="different_physical_or_read_history";break
    else:
        if len(a["reads"])!=len(b["reads"]):out["stop"]="different_token_window_count"
    return out
