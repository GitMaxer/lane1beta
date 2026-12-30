"""Diagnostic passive native teacher witness: never patch _learn_token or writer.
Actual native loop.learn retains unmodified prediction credit and all writes.
"""
from __future__ import annotations
import contextlib,functools,inspect,math,threading,os,textwrap
import numpy as np
import torch
from typed_geometry import require,sha,canon
from acquisition_v12 import h,vec,enc,exact_sgd_expected,SOURCE_SHA
from crossed_v7 import Source

class PassiveScope:
    def __init__(self,loop,lesson_sources):
        self.loop=loop;self.lesson_sources=dict(lesson_sources);self.mode='stock_passive_original';self.patched_sha='no_native_writer_patch'
        self.rows=[];self.current=None;self.thread=None;self.source=None;self.original=None
    def _own(self):require(self.thread==(os.getpid(),threading.get_ident()),'live observer owner/thread')
    def __enter__(self):
        from ziwago.cortex.spiking_language import SpikingLanguageLoop,require_quiescent_prediction_credit
        require(self.thread is None and '_learn_token'not in vars(self.loop)and getattr(self.loop._learn_token,'__func__',None)is SpikingLanguageLoop._learn_token,'actual untouched native writer')
        require(sha(textwrap.dedent(inspect.getsource(SpikingLanguageLoop._learn_token)).encode())==SOURCE_SHA,'exact stock native writer')
        require_quiescent_prediction_credit(self.loop,'V12c passive native observer')
        self.original=self.loop._learn_token.__func__;self.thread=(os.getpid(),threading.get_ident());return self
    def __exit__(self,*_):
        self._own();require(self.current is None and '_learn_token'not in vars(self.loop)and self.loop._learn_token.__func__ is self.original,'native writer never patched')
        self.thread=None;self.source=None;return False
    def prepared(self,s,ids):
        self._own();require(self.current is None and type(s)is Source and s in self.lesson_sources.values()and type(ids)is tuple and ids,'actual exact source')
        self.source=(s,ids)
    @contextlib.contextmanager
    def teacher(self,out,target,position,lesson_id,mod):
        from ziwago.cortex.spiking_language import _PREDICTIONS,_credit_stamp
        self._own();loop=self.loop;s=self.lesson_sources.get(lesson_id)
        require(self.current is None and self.source is not None and self.source[0]==s,'exact actual source lesson')
        require(type(position)is int and type(target)is int and getattr(out,'language_onset',None)==(position==0),'actual teacher phase')
        p=_PREDICTIONS.get(loop);require(p is not None and p[0]is out and p[3]==_credit_stamp(loop,out,p[2]),'actual native prediction receipt before original learn')
        require(type(p[2])is torch.Tensor and p[2].dtype==torch.float32 and p[2].shape==(len(loop.token_ids),)and torch.isfinite(p[2]).all(),'actual native teacher score tensor')
        frames=tuple(out.zone_event_frames);ticks=tuple(f.tick_id for f in frames)
        require(ticks and all(type(t)is int for t in ticks)and all(b>a for a,b in zip(ticks,ticks[1:])),'actual physical teacher chronology')
        scores=p[2].detach();read=loop.decoder_input(loop.last_features).detach();error=-torch.softmax(scores,dim=0);ix=loop.token_to_col[target];error[ix]+=1.
        require(read.dtype==torch.float32 and error.dtype==torch.float32 and torch.isfinite(read).all()and torch.isfinite(error).all(),'actual native prediction read/error')
        gain=float(loop.learning_rate)*min(2.5,max(0.,float(mod)))
        optimizer_ok=getattr(loop,'projector_optimizer','sgd')=='sgd'and getattr(loop,'projector_weight_decay',0.)==0. and loop.w_projector.device.type=='cpu'
        eventful=bool(loop.last_spike_nonzero);before=h(loop.w_projector)
        expected=exact_sgd_expected(loop.w_projector,read,error,gain)if eventful and optimizer_ok else None
        self.current=dict(out=out,target=target,position=position,lesson=lesson_id,source=s,bpe_sha=sha(canon(self.source[1])),ticks=ticks,
            actual_phase=dict(onset=bool(out.language_onset),position=position,active=[list(f.active_zone_ids)for f in frames]),
            teacher_read_b64=enc(vec(read)),teacher_read_sha=h(read),scores_b64=enc(vec(scores)),scores_sha=h(scores),error_sha=h(error),target_col=ix,target_score=float(scores[ix]),top_score=float(scores.max()),
            target_rank=int((scores>scores[ix]).sum())+1,teacher_error=float(error[ix]),score_count=len(scores),raw_gain=gain,raw_dose=gain*float(read.double().norm())*float(error.double().norm()),
            expected=expected,before=before,updates=loop.total_updates,optimizer_supported=optimizer_ok,eventful=eventful,result=False)
        try:
            yield self
            require(self.current['result'],'ordinary actual learn result missing')
        finally:self.current=None
    def result(self,r):
        self._own();c=self.current;loop=self.loop
        require(c is not None and not c['result'],'actual ordinary native result once')
        from ziwago.cortex.spiking_language import _PREDICTIONS
        require(loop not in _PREDICTIONS and getattr(c['out'],'_credit_used',False),'actual native credit consumed once')
        scored=r.get('loss_status')=='scored';require(scored==c['eventful']and bool(r.get('updated'))==scored and loop.total_updates-c['updates']==int(scored),'actual event and update accounting')
        after=h(loop.w_projector);delta=float(r.get('readout_applied_delta_norm',0.))
        if scored:
            require(h(loop.last_token_error)==c['error_sha'],'actual native teacher error matches observed ordinary prediction')
            if c['expected']is not None:
                require(c['expected']['before']==c['before']and c['expected']['expected_after']==after and abs(c['expected']['rounded_norm']-delta)<=2e-6,'actual stock W exactly matches precomputed rounded native update')
        else:require(after==c['before'],'eventless ordinary W unchanged')
        q={k:v for k,v in c.items()if k not in ('out','source','expected','before','updates','result','experience')}
        q.pop('lesson');q.pop('target');q.update(lesson_id=c['lesson'],teacher_target=c['target'],source=c['source'].source_id,source_sha=c['source'].digest,source_split=c['source'].split,
            scored=scored,loss_status=r.get('loss_status'),actual_delta_norm=delta,w_applied=delta,w_before=c['before'],w_after=after,
            delta_certificate=c['expected'],candidate_status='passive_unmodified_native_writer',temporal_applied=float(r.get('temporal_encoder_applied_delta_norm',0.)),mesh_applied=float(r.get('mesh_update_norm',0.)))
        q['receipt_sha']=sha(canon(q));self.rows.append(q);c['result']=True

@contextlib.contextmanager
def source_scope_no_reencode(core,scope,rows,by,emit,hook):
    """The actual training Pair consumes already frozen IDs; no observer calls encode_text."""
    lookup={r['prompt']:r for r in rows};old=core._prepare_language_query
    @functools.wraps(old)
    def prepare(prompt,q,*a,**kw):
        r=lookup.get(prompt);require(r is not None and prompt.encode()==by[r['key']].raw,'exact actual decoded ordinary training source')
        s=by[r['key']];ids=tuple(r['prompt_ids'])
        from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
        pieces=tuple(bytes(_GPT2_BYTE_DECODER[c]for c in core._id_to_token_raw[t])for t in ids)
        require(b''.join(pieces)==b' '+s.raw,'exact actual ordinary training input BPE byte witness')
        out=old(prompt,q,*a,**kw);scope.prepared(s,ids)
        emit(dict(stage='v12c_actual_prepare',source=s.source_id,source_sha=s.digest,token_ids=ids,pieces_sha=[sha(p)for p in pieces],
                  selected_query_sha=h(out[0]),poles=[h(x)for x in out[1]],observer_extra_encode_calls=0))
        return out
    with hook(core,'_prepare_language_query',prepare):yield
