"""Y21 event row contract, expanded from two to four source-qualified axes."""
import dataclasses,hashlib,inspect,textwrap
from pathlib import Path
import torch
import leaf as el
import quaternion_leaf as ql
import quad_panel as qp
import relation_writer as rw
import panel as rp
from pilot_scope import LiteralOccurrence,Registry,PilotScope
from edge_index import EdgeIndex,Cue
from trace_bank import FactTraceBank

MODES=("stable","leaf_only","q4","axis_reuse")
PINS={el:"aae26a2d2d07bff97daf410ff2f6e99259dcaed7b1a8bac17cb98f7a958307fb",ql:"33dd7faa06c77b1a7cff196fd3f4114614987d26e23e52f729102581a7bafaf7"}
el.req(all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h for m,h in PINS.items()),"exact Y21 source and algebra")

def derive(e,a,b):
    if e.source_status!="witnessed" or e.operation!="partner" or e.context.literal not in qp.CONTEXTS:return None
    s=rp.SCOPE+"|operation:"+e.operation+"|event_context:"+e.context.literal
    el.req(type(a)is LiteralOccurrence and type(b)is LiteralOccurrence and a.key==e.key and a.scope==b.scope==rp.SCOPE and (a.source_id,a.revision,a.raw)==(b.source_id,b.revision,b.raw)==(e.source_id,e.revision,e.raw),"exact original stable source pair")
    for r,o,sc in ((a,e.cue,"person"),(b,e.context,"place")):
        el.req((r.start,r.end,r.role,r.identity,r.source_class)==(o.start,o.end,o.role,o.literal,sc),"exact independently observed leaf span")
    return tuple(dataclasses.replace(r,scope=s,occurrence_id="leaf:"+r.occurrence_id)for r in (a,b))

def axis(context,mode):
    el.req(context in qp.CONTEXTS and mode in MODES,"bounded independently witnessed Q4 context")
    i=qp.CONTEXTS.index(context)
    return i if mode=="q4" else i%2 if mode=="axis_reuse" else 0

def geometry(anchor,context,mode,train):
    el.req(type(train)is bool and isinstance(anchor,torch.Tensor) and anchor.device.type=="cpu","actual native CPU anchor")
    i=axis(context,mode)
    a=ql.event_action(anchor.detach().numpy(),i)
    return (anchor if i==0 else torch.from_numpy(a),i!=0)

class QuadWriter(el.EventWriter):
    def __init__(self,core,events,facts,mode):
        el.req(mode in MODES,"fixed Q4 arms")
        rw.RelationWriter.__init__(self,core,events,facts)
        self.mode21=mode
        self.leaf_registry=self.registry;self.leaves={}
        for sid,pair in self.receipts.items():
            if derive(self.events[sid],*pair) is not None:self.leaves[sid]=pair
        if mode!="stable":
            self.fact_bank.close();self.index.close();self.scope.close()
            self.leaf_registry=Registry();self.leaves={}
            for sid,pair in self.receipts.items():
                derived=derive(self.events[sid],*pair)
                if derived:
                    for r in derived:self.leaf_registry.add(r)
                    self.leaves[sid]=derived
            self.scope=PilotScope(self.ro,self.leaf_registry,capacity=128)
            self.index=EdgeIndex(self.ro,self.scope,tuple(self.schemas.values()),cap=512)
            self.fact_bank=FactTraceBank(self.ro,self.index,cap=512,total_cells=32768)
            self.cues={}
            for sid,(a,b) in self.leaves.items():
                c=Cue(self.schemas[a.role],(a,b),(self.events[sid].operation,b.identity),())
                self.cues[sid]=self.index.declare(self.ro,c);el.req(self.cues[sid]is c,"exact scoped event leaf")
    def leaf_current(self,sid):
        pair=self.leaves.get(sid);stable=self.receipts.get(sid);e=self.events.get(sid)
        if not pair or not stable or e is None:return False
        if not all(el.current_exact(self.registry,r)for r in stable)or not all(el.current_exact(self.leaf_registry,r)for r in pair):return False
        return pair==stable if self.mode21=="stable" else pair==derive(e,*stable)

class QuadQuery(el.EventQuery):
    pass
# Reuse original exact Y21 audited native cleanup, with only geometry function
# bound to Q4. No global module mutation, target-dependent coordinate or native change.
src=textwrap.dedent(inspect.getsource(el.EventQuery.cleanup))
ns=dict(vars(el),geometry=geometry)
exec(compile(src,"<Y22 exact Y21 cleanup with explicit Q4 geometry>","exec"),ns)
QuadQuery.cleanup=ns["cleanup"]
