"""Training-only actual opposite-context source pair positive margin constraint."""
import math
import torch
import margin_guard as mg
from projector_guard import sha
from fresh_source_alias_capture import tensor
MODES=('pair_stock','pair_protect','pair_dose')
BASE=mg.Guard
def source_parts(s):
    t=s.split('-')
    mg.req(len(t)==5 and t[0]=='train'and t[1]in ('0','1')and t[2]in ('0','1','2','3')and t[3]in ('giver','receiver')and t[4]in ('0','1'),'actual shared fixed source lesson')
    return t[1],(t[2],t[3])
class PairGuard(BASE):
    def __init__(self,mode,emit):
        mg.req(mode in MODES,'pair mode');super().__init__('protect',emit);self.pair_mode=mode
    def __call__(self,W,x,e,gain,**kw):
        c=self.scope.current if self.scope else None;loop=self.loop
        mg.req(c is not None and self.scope.active and W is loop.w_projector and kw.get('optimizer')=='sgd'and kw.get('weight_decay')==0.,'actual stock SGD only')
        if c['role']=='STOP':return super().__call__(W,x,e,gain,**kw)
        mg.req(c['role']=='ONSET'and c['target']!=50256 and math.isfinite(gain)and gain>0 and x.ndim==1 and x.dtype==torch.float32 and bool(torch.isfinite(x).all())and float(x.norm())>1e-8 and bool(torch.isfinite(e).all()),'actual scored onset')
        target=c['target'];col=loop.token_to_col[target]
        mg.req(float(e[col])>0 and int((e>0).sum())==1,'actual CE teacher')
        source=c['lesson_id'].split('-',2)[2];ctx,key=source_parts(source)
        prev=[(k,v)for k,v in self.bank.items()if source_parts(k)[1]==key and source_parts(k)[0]!=ctx and v[1]!=target]
        z=x;records=[];mathrow=dict(active=0,sweeps=0,fallback=False,ratio=1.)
        if prev:
            X=torch.stack([r[0]for k,r in prev]).double();cols=[loop.token_to_col[r[1]]for k,r in prev]
            def margins():return (X*(W[:,cols].double()-W[:,col:col+1].double()).T).sum(1)
            before=margins();floor=before.clamp(min=0.,max=mg.FLOOR);eligible=before>0.
            coeff=gain*(e[cols].double()-e[col].double());A=coeff[:,None]*X
            candidate,mathrow=mg.project(x,A[eligible],(floor-before)[eligible])
            if self.pair_mode=='pair_protect':z=candidate
            elif self.pair_mode=='pair_dose':z=x*(float(candidate.double().norm())/float(x.double().norm()))
            predicted=before+A@z.double();native=before+A@x.double()
            out=self.original(W,z,e,gain,**kw);after=margins()
            if self.pair_mode=='pair_protect'and bool(eligible.any()):
                mg.req(float((floor[eligible]-after[eligible]).max())<=3e-5,'rounded positive competing margin floor')
            mg.req(float((after-predicted).abs().max())<=3e-5*max(1.,float(after.abs().max())),'rounded credit arithmetic discrepancy')
            records=[dict(source=k,target=r[1],feature_sha=sha(r[0]),eligible=bool(eligible[i]),before=float(before[i]),floor=float(floor[i]),native=float(native[i]),predicted=float(predicted[i]),after=float(after[i]))for i,(k,r)in enumerate(prev)]
        else:out=self.original(W,z,e,gain,**kw)
        self.emit(dict(stage='pair_credit',mode=self.pair_mode,role='ONSET',lesson_id=c['lesson_id'],target=target,ticks=list(c['ticks']),teacher_w_before=c['w_before'],feature=tensor(x),projected=tensor(z),native_error_sha=sha(e),gain=float(gain),records=records,math=mathrow,native_update_norm=out[0],native_applied_norm=out[1],execution_permitted=False))
        self.bank[source]=(x.detach().clone(),target);mg.req(len(self.bank)<=mg.CAP,'bounded prior observed bank')
        return out
