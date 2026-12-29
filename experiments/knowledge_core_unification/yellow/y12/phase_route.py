"""One disposable source-qualified fact phase adapter. No target access."""
import hashlib
from pathlib import Path
import relation_query as rq
import relation_token as rt
from ziwago.organism.trainer_handoff import data_sha256
QUERY_SHA='5cdbc88b8f5d1bd9d4abaf84b7870bf6414f4eaf8d9c28143c39b46d34ab258a'
MODES=('context','fact','onset','continuation')
def req(v,m):
    if not v:raise RuntimeError(m)
def phase_allowed(route,pos):
    req(route in MODES and type(pos)is int and pos>=0,'explicit valid native phase')
    return route=='fact' or (route=='onset' and pos==0) or (route=='continuation' and pos>0)
class Query(rq.RelationQuery):
    def __init__(self,core,writer,route,emit):
        req(route in MODES and hashlib.sha256(Path(rq.__file__).read_bytes()).hexdigest()==QUERY_SHA,'exact common source/fact query scope')
        super().__init__(core,writer,'context'if route=='context'else'fact',emit)
        self.route=route
    def fact_context(self,core,proposal,syntax_query,prefix,pos):
        # Original current fact permit, selected actual source row and committed
        # prefix are qualified before phase withholding. No direct payload
        # content passed anywhere except exact native existing apical context.
        ctx=super().fact_context(core,proposal,syntax_query,prefix,pos)
        eligible=ctx.get('trace_status')=='unique'
        allow=phase_allowed(self.route,pos)
        if eligible:req(rt.prefix_gate(ctx['trace'],prefix,pos),'actual committed prefix')
        self.emit(dict(stage='phase_route',route=self.route,source=proposal.cue.source_id,pos=pos,prefix=list(prefix),current_trace=eligible,row=ctx.get('pole_idx'),trace_sha=data_sha256(ctx['trace'])if eligible else None,phase_allowed=allow,issued=eligible and allow,execution_permitted=False))
        return ctx if allow else rt.no_trace('qualified_fact_phase_withheld')
