"""Experimental, training-only receipt recorder for an isolated P19 owner.
This module is never imported by the production runtime.
"""
from __future__ import annotations
import base64,contextlib,gzip,hashlib,json,math,threading
from pathlib import Path
import torch

EOS=50256;V=50257
def req(v,m):
    if not v:raise RuntimeError(m)
def sha(x):
    a=x.detach().cpu().contiguous().numpy()
    return hashlib.sha256(memoryview(a).cast('B')).hexdigest()
def tensor(x):
    req(x.dtype==torch.float32 and x.ndim==1 and bool(torch.isfinite(x).all()),'float32 finite actual vector')
    b=x.detach().cpu().contiguous().numpy().tobytes()
    return dict(dtype='float32',shape=list(x.shape),sha256=hashlib.sha256(b).hexdigest(),b64=base64.b64encode(b).decode('ascii'))
def native_margins(scores,target):
    req(scores.ndim==1 and len(scores)==V and type(target)is int and 0<=target<V,'full target vocabulary')
    req(bool(torch.isfinite(scores).all()),'finite full native scores')
    vals=scores.detach();copy=vals.clone();copy[target]=-torch.inf
    rival=int(copy.argmax());other=copy.clone();other[EOS]=-torch.inf
    non_eos=int(other.argmax())
    return dict(winner=int(vals.argmax()),target_rank=1+int((vals>vals[target]).sum()),global_rival=rival,
        non_eos_rival=non_eos,global_margin=float(vals[target]-vals[rival]),non_eos_margin=float(vals[target]-vals[non_eos]),
        eos_margin=float(vals[target]-vals[EOS]) if target!=EOS else None)
class Recorder:
    def __init__(self,path,initial_w):
        self.path=Path(path);self.initial_w=Path(initial_w);req(not self.path.exists()and not self.initial_w.exists(),'unique receipt destination')
        self.rows=0;self.current=None;self.credit=None;self.scope=None;self.owner=None;self._ids=set()
        self.thread=threading.get_ident();self.f=self.path.open('xb');self.gz=gzip.GzipFile(fileobj=self.f,mode='wb',mtime=0,filename='')
    def close(self):
        self.gz.close();self.f.close()
    def bind(self,credit,owner):
        req(self.credit is None and self.current is None and threading.get_ident()==self.thread,'single experimental recorder')
        self.credit=credit;self.owner=owner
    def unbind(self):
        req(self.current is None,'uncompleted receipt');self.credit=None;self.scope=None
    def write(self,row):
        self.gz.write(json.dumps(row,separators=(',',':'),allow_nan=False).encode()+b'\n')
    def start(self,scope,out,target):
        from ziwago.cortex import spiking_language as sl
        req(self.credit is not None and self.scope in (None,scope)and self.current is None and threading.get_ident()==self.thread,'isolated native teacher scope')
        self.scope=scope;c=scope.current;loop=scope.loop;credit=self.credit
        req(c is not None and loop is credit.loop and out is c['out']and target==c['target'],'current teacher source')
        k=(c['lesson_id'],c['position']);req(k not in self._ids,'one-shot teacher identity')
        self._ids.add(k)
        receipt=sl._PREDICTIONS.get(loop)
        req(receipt is not None and len(receipt)==4 and receipt[0] is out and not getattr(out,'_credit_used',False),'live actual prediction receipt')
        _,previous,scores,stamp=receipt
        req(stamp==sl._credit_stamp(loop,out,scores),'unchanged native forward owner/stamp')
        req(list(loop.token_ids)==list(range(V)) and loop.token_to_col[target]==target,'full native vocab order')
        feat=loop.last_features
        # decoder_input is nonmutating exact same linear operator as actual predict and writer.
        read=loop.decoder_input(feat)
        req(bool(torch.isfinite(read).all()) and read.ndim==1 and scores.ndim==1 and len(scores)==V,'actual finite teacher read')
        req(torch.equal((read.to(loop.w_projector)@loop.w_projector).to(feat),scores),'actual receipt independently recomputed from native read/W')
        q=credit.query
        req(q.event is not None and q.event.split=='train'and credit.writer.current_event is q.event and c['lesson_id'].endswith('-'+q.event.source_id),'actual current native training source')
        req(q.receipt is not None and q.context is not None and credit.writer.registry.current(q.receipt) and credit.writer.registry.current(q.context),'current cue/context receipts')
        eventful=bool(loop.last_spike_nonzero)
        req(sha(loop.w_projector)==c['w_before'],'W owner bytes at teacher entry')
        if self.rows==0:
            with self.initial_w.open('xb') as f:
                # complete starting W raw once, streaming no detached storage of subsequent W matrices.
                f.write(memoryview(loop.w_projector.detach().cpu().contiguous().numpy()).cast('B'))
        self.current=dict(lesson_id=c['lesson_id'],position=c['position'],phase=c['role'],ticks=list(c['ticks']),
            owner_initial=self.owner,chemistry_phase=str(credit.core.chemistry.phase),native_clock=int(credit.core.chemistry.tick),updates_before=c['updates_before'],teacher_modulation=c['mod'],source=q.event.source_id,source_raw_sha=q.receipt.raw_sha,cue_occurrence=q.receipt.occurrence_id,
            context_identity=q.context.identity,registry_epoch=credit.writer.registry.epoch,
            target=target,eventful=eventful,W_before=c['w_before'],feature=tensor(feat),read=tensor(read),scores=tensor(scores),
            margin=native_margins(scores,target) if eventful else None,writer=None)
    def writer(self,W,x,e,gain,kw,original):
        r=self.current
        req(r is not None and self.scope.current is not None and r['eventful']and r['writer']is None,'one current eventful teacher writer')
        req(W is self.credit.loop.w_projector and W.ndim==2 and W.shape==(len(x),V) and sha(W)==r['W_before'],'same actual W pre-update')
        req(sha(x)==r['read']['sha256'],'exact observed native writer read')
        # Actual stored native scores from prediction receipt, not a reconstruction-derived teacher.
        ss=base64.b64decode(r['scores']['b64'],validate=True)
        s=torch.frombuffer(bytearray(ss),dtype=torch.float32)
        want=-torch.softmax(s,dim=0);want[r['target']]+=1
        req(torch.equal(e.cpu(),want),'exact native local CE direction')
        req(kw.get('optimizer','sgd')=='sgd' and kw.get('weight_decay',0.)==0. and math.isfinite(float(gain))and gain>=0.,'known rank-one writer controls')
        q=self.credit.query;scope=q.source_scope
        req(scope is not None and len(scope._selected)==1,'native selected source witness')
        obj,p,_=scope._selected[0]
        req(scope.resolve_selected(self.credit.core,obj)is p and scope.validate_current(self.credit.core,p) and p.cue is q.receipt and p.context is q.context,'native current selected source object')
        # Call existing stock-observe credit exactly once. It already passes x unchanged in stock.
        req(self.credit.mode=='stock','stock-only instrumentation')
        result=original(W,x,e,gain,**kw)
        r['writer']=dict(gain=float(gain),optimizer='sgd',weight_decay=0.,error=tensor(e),actual_norm=float(result[1]),
            raw_norm=float(result[0]),W_after=sha(W),cue_key=list(p.cue.key),operation=p.operation)
        return result
    def finish(self,scope,result):
        r=self.current;c=scope.current
        req(r is not None and c is not None and c['result'],'native teacher result recorded')
        row=scope.rows[-1];scored=bool(row['scored'])
        req(scored==r['eventful'] and (r['writer'] is not None)==scored,'native writer/event status')
        req(row['lesson_id']==r['lesson_id'] and row['position']==r['position'] and row['target']==r['target'],'exact completed teacher join')
        req(row['w_before']==r['W_before'],'same teacher W')
        if scored:
            req(row['w_after']==r['writer']['W_after'] and abs(row['w_applied']-r['writer']['actual_norm'])<1e-8,'same actual post-W/norm')
        else:req(row['w_after']==r['W_before'] and row['w_applied']==0.,'eventless wrote W')
        r.update(scored=scored,W_after=row['w_after'],w_applied=row['w_applied'],loss_status=row['loss_status'])
        self.write(r);self.rows+=1;self.current=None
