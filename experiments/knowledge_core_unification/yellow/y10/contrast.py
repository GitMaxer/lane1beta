"""Frozen context-only frame from actual shared cue-only SourceScope receipts."""
import contextlib,hashlib,importlib.util
from pathlib import Path
import torch
import relation_query as rq
import relational_fact_proposal as lp
import relation_writer as rw
from fresh_source_alias_capture import tensor
from y02_audit import arr
from ziwago.organism.trainer_handoff import data_sha256
P=Path(__file__).resolve().parents[2]/'purple_context_v7'/'geometry.py'
SHA='b77b081b975f8ac0637719dd4235be43e2dfb021149e5c39f66a9b9d2add8ccc'
MODES=('raw','center','sham')
CAT=tuple(f'train-{ctx}-{i}-{role}-{w}' for ctx in (0,1) for i,role in ((0,'giver'),(ctx,'receiver')) for w in (0,1))
def req(v,m):
    if not v:raise RuntimeError(m)
req(hashlib.sha256(P.read_bytes()).hexdigest()==SHA,'exact common Purple contrast')
sp=importlib.util.spec_from_file_location('common_purple_binary_contrast',P);geo=importlib.util.module_from_spec(sp);sp.loader.exec_module(geo)
class Frame:
    def __init__(self,writer,panels):
        req(type(writer)is rw.RelationWriter and set(panels)==set(CAT),'exact actual training source catalog')
        self.writer=writer;records=[];groups={};receipts=[]
        for k in CAT:
            r=panels[k];event=writer.events[k];cue,ctx=writer.receipts[k]
            req(writer.registry.current(cue)and writer.registry.current(ctx)and event.split=='train'and ctx.identity==event.context.literal,'current training-only context source')
            t=[a for a in r['scoped']if a['stage']=='relation_token_transport']
            req(len(t)==1 and t[0]['source']==k and t[0]['source_proposal'] and t[0]['applied'],'actual cold native source proposal')
            base=torch.from_numpy(arr(t[0]['context_residual']).copy())
            req(data_sha256(base)==t[0]['context_sha'],'exact cold context vector')
            u=geo.unit(base[geo.block(cue.role)])
            key=(cue.role,ctx.identity)
            if key in groups:req(torch.allclose(groups[key],u,rtol=0.,atol=2e-7),'source wrapper context not stable')
            else:groups[key]=u
            receipts.extend((cue,ctx));records.append(dict(source=k,context=ctx.identity,role=cue.role,unit=tensor(u),raw_source_ids=r['scoped'][0].get('actual_source_ids')))
        self.groups=groups;self.receipts=tuple(receipts)
        contexts=tuple(sorted({ctx for _,ctx in groups}))
        req(len(groups)==4 and len(contexts)==2,'complete two-role binary source frame')
        self.centers={role:torch.stack([groups[role,c]for c in contexts]).mean(0)for role in ('giver','receiver')}
        req(torch.allclose(self.centers['giver'],self.centers['receiver'],rtol=0.,atol=2e-7),'same observed context geometry in complementary role block')
        self.pin=data_sha256([self.centers['giver'],self.centers['receiver']]);self.records=records
    def validate(self):
        req(all(self.writer.registry.current(r)for r in self.receipts)and data_sha256([self.centers['giver'],self.centers['receiver']])==self.pin,'stale/changed frozen source frame')
    def transform(self,p,res,mode):
        self.validate();req(p.context_residual64 is res and mode in MODES,'actual issued source residual identity')
        key=(p.cue.role,p.context.identity)
        if key not in self.groups:return res,'unenrolled_raw'
        req(torch.allclose(geo.unit(res[geo.block(p.cue.role)]),self.groups[key],rtol=0.,atol=2e-7),'current context frame geometry changed')
        return geo.contrast(res,p.cue.role,self.centers[p.cue.role],mode),mode

class Query(rq.RelationQuery):
    def __init__(self,core,writer,mode,emit,frame,geometry):
        super().__init__(core,writer,mode,emit);self.frame=frame;self.geometry=geometry
    @contextlib.contextmanager
    def scope(self,training=False):
        original=lp.mix_native
        def mix(x,res,mode):
            s=self.source_scope;req(s is not None and len(s._selected)==1,'actual current selected source')
            selected,p,h=s._selected[0]
            req(s.resolve_selected(self.core,selected)is p and p.context_residual64 is res,'actual selected source proposal continuity')
            effective,kind=self.frame.transform(p,res,self.geometry)
            y,applied=original(x,effective,mode)
            self.emit(dict(stage='contrast_transport',source=p.cue.source_id,role=p.cue.role,context=p.context.identity,geometry=kind,frame_pin=self.frame.pin,raw=tensor(res),effective=tensor(effective),native=tensor(x),transmitted=tensor(y),applied=applied,execution_permitted=False))
            return y,applied
        with super().scope(training=training),rw.sw.hook(lp,'mix_native',mix):yield
