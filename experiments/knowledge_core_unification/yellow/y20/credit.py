"""Experimental causal source-history local eligibility rotation, disposable A72 only."""
import math,torch,hashlib,base64
from pathlib import Path
import margin_guard as mg
from projector_guard import sha
from fresh_source_alias_capture import tensor
import source_contrast_history_reference as sh
MODES=('stock_direction','contrast','sham','same_context')
PIN='690a8cb64ac4b2aa680ad5c1b0ec3e448d4e8c7438900822ec167aa869fd95e9'
def error_receipt(e):
    mg.req(e.dtype==torch.float32 and e.shape==(50257,) and e.device.type=="cpu" and bool(torch.isfinite(e).all()),"bounded actual CE")
    raw=e.detach().contiguous().numpy().tobytes()
    return dict(shape=[50257],dtype="float32",sha256=hashlib.sha256(raw).hexdigest(),b64=base64.b64encode(raw).decode())
def rotate(x,d):
    xx=x.double();u=xx/xx.norm();v=d.double()
    mg.req(abs(float(u@v))<2e-6 and abs(float(v.norm())-1)<2e-6,'orthogonal common-dose tangent')
    return ((u+sh.DOSE*v)*(xx.norm()/math.sqrt(1+sh.DOSE**2))).to(x)
def rounded_stock(W,x,e,gain):
    # Same original stock arithmetic on bounded local tiles; no mutation or second native call.
    rows=max(1,(4<<20)//(W.element_size()*W.size(1)));applied=[]
    for i in range(0,len(W),rows):
        tile=W[i:i+rows];after=tile.clone();after.add_(torch.outer(x[i:i+rows],e),alpha=gain)
        applied.append((tile-after).norm())
    return float(torch.stack(applied).norm())
class Guard(mg.Guard):
    def __init__(self,mode,emit,core,writer):
        mg.req(mode in MODES and hashlib.sha256(Path(sh.__file__).read_bytes()).hexdigest()==PIN,'fixed causal history reference')
        super().__init__('protect',emit);self.mode20=mode;self.owner=core;self.writer=writer
        self.history=sh.SourceHistory(core,writer.registry,0,capacity=32)
    def close(self):self.history.close()
    def __call__(self,W,x,e,gain,**kw):
        c=self.scope.current if self.scope else None;loop=self.loop
        mg.req(c is not None and self.scope.active and W is loop.w_projector and loop is self.owner.spiking_language_loop and kw.get('optimizer')=='sgd'and kw.get('weight_decay')==0.,'actual stock SGD only')
        if c['role']=='STOP':return super().__call__(W,x,e,gain,**kw)
        mg.req(c['role']=='ONSET'and c['position']==0 and c['target']!=50256 and math.isfinite(gain)and gain>0 and sh.feature_ok(x) and bool(torch.isfinite(e).all()),'actual scored onset')
        source=c['lesson_id'].split('-',2)[2];writer=self.writer
        hit=[r for r in writer.actual_sources if r[0]==source]
        mg.req(writer.writer_active and len(hit)==1 and writer.events[source].split=='train'and hit[0][1] is writer.receipts[source][0] and hit[0][2] is writer.receipts[source][1],'native BPE source join')
        _,cue,context,ids,cue_ids=hit[0]
        mg.req(writer.registry.current(cue)and writer.registry.current(context)and sum(ids[i:i+len(cue_ids)]==cue_ids for i in range(len(ids)-len(cue_ids)+1))==1,'current exact witnessed source')
        col=loop.token_to_col[c['target']];mg.req(float(e[col])>0 and int((e>0).sum())==1,'actual CE teacher')
        r=self.history.begin(self.owner,0,cue,context,x,tuple(c['ticks']),c['lesson_id'],eventful=True,position=0)
        try:
            props={m:self.history.propose(self.owner,0,r,m)for m in ('contrast','sham','same_context')}
            common=all(q is not None and self.history.valid(self.owner,0,r,q)for q in props.values())
            z=rotate(x,props[self.mode20].direction)if common and self.mode20!='stock_direction'else x
            stock=rounded_stock(W,x,e,gain)if common else None
            out=self.original(W,z,e,gain,**kw)
            mg.req(stock is None or abs(out[1]-stock)<=1e-7+3e-5*max(stock,out[1]),'actual rounded matched norm')
            self.history.commit(self.owner,0,r,sh.CompletedWriter(c['lesson_id'],0,r.tick,r.feature_sha256))
        except BaseException:
            if self.history.counts()['pending']:self.history.abort(self.owner,0,r)
            raise
        self.emit(dict(stage='history_credit',mode=self.mode20,role='ONSET',lesson_id=c['lesson_id'],source=source,cue=cue.occurrence_id,context=context.occurrence_id,ticks=list(c['ticks']),target=c['target'],teacher_w_before=c['w_before'],feature=tensor(x),projected=tensor(z),native_error_sha=sha(e),error=error_receipt(e),gain=float(gain),common=common,proposals={m:None if q is None else dict(prior=q.prior_event,prior_tick=q.prior_tick,direction=tensor(q.direction),dose=q.dose)for m,q in props.items()},native_update_norm=out[0],native_applied_norm=out[1],same_state_stock_rounded_norm=stock,history_counts=self.history.counts(),execution_permitted=False))
        self.bank[source]=(x.detach().clone(),c['target']);mg.req(len(self.bank)<=mg.CAP,'bounded prior observed bank')
        return out
