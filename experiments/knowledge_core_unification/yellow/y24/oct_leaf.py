"""Fresh versioned Q8 event leaves using the exact Y21 native transaction."""
import dataclasses,hashlib,inspect,textwrap
from pathlib import Path
import torch
import leaf as el
import quad_leaf as old
import octonion_extension as octo
import oct_panel as op
import relation_writer as rw
import panel as rp
from pilot_scope import LiteralOccurrence,Registry,PilotScope
from edge_index import EdgeIndex,Cue
from trace_bank import FactTraceBank

MODES=("q8","reuse4","leaf_only")
VERSION="octonion-v1"
PINS={old:"d987ecd32c422fc76e1aae495ab2f20eb955182201d250da300eb6c7fc6e597c",octo:"a10c9173c648f4aa757890af300425f2710384a9ce029db40094625f19718ce3",**old.PINS}
el.req(all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h for m,h in PINS.items()),"exact Q4 source and Q8 algebra")
def derive(e,a,b):
    if e.source_status!="witnessed" or e.operation!="partner" or e.context.literal not in op.CONTEXTS:return None
    s=rp.SCOPE+"|geometry:"+VERSION+"|operation:"+e.operation+"|event_context:"+e.context.literal
    el.req(type(a)is LiteralOccurrence and type(b)is LiteralOccurrence and a.key==e.key and a.scope==b.scope==rp.SCOPE and (a.source_id,a.revision,a.raw)==(b.source_id,b.revision,b.raw)==(e.source_id,e.revision,e.raw),"exact original stable source pair")
    for r,o,sc in ((a,e.cue,"person"),(b,e.context,"place")):
        el.req((r.start,r.end,r.role,r.identity,r.source_class)==(o.start,o.end,o.role,o.literal,sc),"exact independent event observation")
    return tuple(dataclasses.replace(r,scope=s,occurrence_id="leaf:"+r.occurrence_id)for r in (a,b))
def axis(context,mode):
    el.req(context in op.CONTEXTS and mode in MODES,"explicit current Q8 context")
    i=op.CONTEXTS.index(context)
    return i if mode=="q8"else i%4 if mode=="reuse4"else 0
def geometry(anchor,context,mode,train):
    el.req(type(train)is bool and isinstance(anchor,torch.Tensor)and anchor.device.type=="cpu","actual native CPU anchor")
    i=axis(context,mode);a=octo.action(anchor.detach().numpy(),i)
    return (anchor if i==0 else torch.from_numpy(a),i!=0)

class OctWriter(el.EventWriter):
    def __init__(self,core,events,facts,mode):
        el.req(mode in MODES,"fresh versioned event arms")
        rw.RelationWriter.__init__(self,core,events,facts);self.mode21=mode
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
            self.cues[sid]=self.index.declare(self.ro,c);el.req(self.cues[sid]is c,"exact scoped Q8 leaf")
    def leaf_current(self,sid):
        pair=self.leaves.get(sid);stable=self.receipts.get(sid);e=self.events.get(sid)
        if not pair or not stable or e is None:return False
        return all(el.current_exact(self.registry,r)for r in stable)and all(el.current_exact(self.leaf_registry,r)for r in pair)and pair==derive(e,*stable)

class OctQuery(el.EventQuery):pass
src=textwrap.dedent(inspect.getsource(el.EventQuery.cleanup))
ns=dict(vars(el),geometry=geometry)
exec(compile(src,"<Y24 exact Y21 cleanup with explicit versioned Q8 geometry>","exec"),ns)
OctQuery.cleanup=ns["cleanup"]
