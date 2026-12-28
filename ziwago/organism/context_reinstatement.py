"""Wave59: read-only observed-prefix CA3 reinstatement, no next-token lookup."""
import math

ARMS = ("prefix_observe","prefix_reinstate","prefix_query_control")
MIN_RESONANCE = .985
BLEND = .35


def prefix_gate(ctx, prefix, pos, pole_count):
    if type(pos) is not int or pos < 0 or len(prefix)!=pos:
        raise ValueError("Invalid observed prefix")
    if pos == 0:
        return "onset",0.
    if not ctx or ctx.get("trace_status")!="unique":
        return "nonunique",0.
    idx,res=ctx.get("pole_idx"),ctx.get("resonance")
    if (type(idx) is not int or not 0<=idx<pole_count or type(res) not in (int,float)
            or not math.isfinite(res) or res<MIN_RESONANCE):
        return "unqualified_pole",0.
    # Inspect only the already emitted prefix, never trace[pos:] or its tokens.
    trace=ctx.get("trace",())
    if len(trace)<pos or tuple(trace[:pos])!=tuple(prefix):
        return "prefix_mismatch",0.
    return "eligible", BLEND*min(1.,res)


def reinstate_context(ctx, prefix, pos, cue, poles, query, arm):
    import torch
    import torch.nn.functional as F
    if arm not in ARMS:
        raise ValueError("Invalid reinstatement probe")
    status,alpha=prefix_gate(ctx,prefix,pos,len(poles))
    norm=float(cue.norm())
    row={"arm":arm,"status":status,"alpha":0.,"eligible_alpha":alpha,
         "norm_before":norm,"norm_after":norm,"query_pole_cosine":None,"cue_cosine":None}
    if not alpha:
        return cue,row
    pole=poles[ctx["pole_idx"]].detach().to(cue).reshape(-1)
    query=query.detach().to(cue).reshape(-1)
    if (not math.isfinite(norm) or norm<=0 or pole.shape!=cue.shape or query.shape!=cue.shape
            or not bool(torch.isfinite(pole).all() and torch.isfinite(query).all())
            or float(pole.norm())<=0 or float(query.norm())<=0):
        row["status"]="unavailable_cue"
        return cue,row
    p,q,c=(F.normalize(v,p=2,dim=0) for v in (pole,query,cue))
    row["query_pole_cosine"]=float(p.dot(q))
    if arm=="prefix_observe":
        row["status"]="eligible_observe"
        return cue,row
    source=p if arm=="prefix_reinstate" else q
    mix=(1-alpha)*c+alpha*source
    if float(mix.norm())<=0:
        row["status"]="degenerate_mix"
        return cue,row
    result=F.normalize(mix,p=2,dim=0)*norm
    row.update(status="applied",alpha=alpha,norm_after=float(result.norm()),
               cue_cosine=float(c.dot(F.normalize(result,p=2,dim=0))))
    return result,row
