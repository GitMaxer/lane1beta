"""Fresh versioned source-local Q8 conditional frame extension pilot.

Original first eight Q8 event scopes/bytes; only additional axes use the
new explicit chart. Identical literal row/trace authority in reuse control.
"""
import dataclasses,hashlib,inspect,textwrap
from pathlib import Path
import torch
import leaf as el
import oct_leaf as old
import anchored_frame as af
import frame_panel as fp
import relation_writer as rw
import panel as rp
from pilot_scope import LiteralOccurrence,Registry,PilotScope
from edge_index import EdgeIndex,Cue
from trace_bank import FactTraceBank
MODES=("frame10","reuse8")
VERSION=af.VERSION
PINS={**old.PINS,**el.PINS}
def req(v,m):
    if not v:raise RuntimeError(m)
def derive(e,a,b):
    if e.source_status!="witnessed"or e.operation!="partner"or e.context.literal not in fp.CONTEXTS:return None
    if e.context.literal in fp.CONTEXTS[:8]:return old.derive(e,a,b)
    s=rp.SCOPE+"|geometry:"+VERSION+"|operation:"+e.operation+"|event_context:"+e.context.literal
    req(type(a)is LiteralOccurrence and type(b)is LiteralOccurrence and a.key==e.key and a.scope==b.scope==rp.SCOPE and (a.source_id,a.revision,a.raw)==(b.source_id,b.revision,b.raw)==(e.source_id,e.revision,e.raw),"exact original stable source pair")
    for r,o,sc in ((a,e.cue,"person"),(b,e.context,"place")):
        req((r.start,r.end,r.role,r.identity,r.source_class)==(o.start,o.end,o.role,o.literal,sc),"exact independent event observation")
    return tuple(dataclasses.replace(r,scope=s,occurrence_id="leaf:"+r.occurrence_id)for r in (a,b))
class FrameWriter(el.EventWriter):
    def __init__(self,core,events,facts,mode):
        req(mode in MODES and all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h for m,h in PINS.items()),"exact Q8 source helpers")
        rw.RelationWriter.__init__(self,core,events,facts);self.mode21=mode
        self.fact_bank.close();self.index.close();self.scope.close()
        self.leaf_registry=Registry();self.leaves={};self.descriptors={}
        for sid,pair in self.receipts.items():
            d=derive(self.events[sid],*pair)
            if d:
                for r in d:self.leaf_registry.add(r)
                self.leaves[sid]=d
        self.scope=PilotScope(self.ro,self.leaf_registry,capacity=128)
        self.index=EdgeIndex(self.ro,self.scope,tuple(self.schemas.values()),cap=512)
        self.fact_bank=FactTraceBank(self.ro,self.index,cap=512,total_cells=32768)
        self.cues={}
        for sid,(a,b)in self.leaves.items():
            c=Cue(self.schemas[a.role],(a,b),(self.events[sid].operation,b.identity),())
            self.cues[sid]=self.index.declare(self.ro,c);req(self.cues[sid]is c,"exact scoped extension leaf")
    def leaf_current(self,sid):
        pair=self.leaves.get(sid);stable=self.receipts.get(sid);e=self.events.get(sid)
        if not pair or not stable or e is None:return False
        return all(el.current_exact(self.registry,r)for r in stable)and all(el.current_exact(self.leaf_registry,r)for r in pair)and pair==derive(e,*stable)
    def descriptor_digest(self):
        return hashlib.sha256(repr(sorted((k,dataclasses.astuple(v))for k,v in self.descriptors.items())).encode()).hexdigest()
    def event_geometry(self,anchor,context,stable_key,train,emit):
        req(type(train)is bool and isinstance(anchor,torch.Tensor)and anchor.device.type=="cpu"and context in fp.CONTEXTS,"actual CPU source anchor and witnessed context")
        key=tuple(stable_key);a=anchor.detach().numpy();desc=self.descriptors.get(key)
        if desc is None:
            req(train and self.writer_active,"descriptor creation only in actual native source training")
            desc,unused=af.make_descriptor(a,key);self.descriptors[key]=desc
            emit(dict(stage="frame_descriptor",stable_key=key,descriptor=dataclasses.asdict(desc),actual_training=True,execution_permitted=False))
        req(desc.source_key_sha==hashlib.sha256(af.key_bytes(key)).hexdigest()and desc.anchor_sha==hashlib.sha256(a.tobytes()).hexdigest(),"exact existing stable anchor descriptor")
        i=fp.CONTEXTS.index(context)
        if i<8:return old.geometry(anchor,context,"q8",train)
        if self.mode21=="reuse8":
            v=old.octo.action(a,i%8)
            return (anchor if i%8==0 else torch.from_numpy(v)),i%8!=0
        v=af.read_descriptor(a,key,desc,count=i+1)[i]
        return torch.from_numpy(v),True
class FrameQuery(el.EventQuery):pass
src=textwrap.dedent(inspect.getsource(el.EventQuery.cleanup))
before="q,rot=geometry(p.anchor64,p.context.identity,self.writer.mode21,self.writer.writer_active)"
after="q,rot=self.writer.event_geometry(p.anchor64,p.context.identity,p.cue.key,self.writer.writer_active,self.emit)"
req(src.count(before)==1,"exact old geometry seam")
src=src.replace(before,after)
ns=dict(vars(el));exec(compile(src,"<Y34 exact native cleanup with source-bound chart>", "exec"),ns);FrameQuery.cleanup=ns["cleanup"]
