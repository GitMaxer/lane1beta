"""Experimental fixed ONSET population gain, symmetric decoder/credit map."""
import torch
from fresh_source_alias_capture import tensor
def require(v,m):
    if not v:raise RuntimeError(m)
def population_gain(x,gain):
    require(isinstance(x,torch.Tensor)and x.shape[-1]==516 and x.dtype==torch.float32 and 0<=gain<=1,"native coincidence-v1 feature and bounded gain")
    if gain==1.:return x
    y=x.clone();y[...,384:512]*=gain;return y
class GatedPopulationGain:
    # Scoped research-only instance hook; no persistent checkpoint change.
    def __init__(self,writer,train_query,read_query,loop,gain,emit):
        require(getattr(loop,"decoder_axis",None)is None and loop.architecture_id==loop.ARCHITECTURE and loop.d_features==516,"exact native base coincidence decoder")
        self.writer=writer;self.train=train_query;self.read=read_query;self.loop=loop;self.gain=gain;self.emit=emit
        self.original_features=loop.cortical_features;self.original_decoder=loop.decoder_input;self.stamp=None
    def _active(self):
        return self.train if self.writer.writer_active else self.read
    def features(self,out,*args,**kw):
        raw=self.original_features(out,*args,**kw);q=self._active();sid=q.event.source_id if q.event else None
        authorized=False
        if bool(out.language_onset)and self.loop.last_spike_nonzero and sid is not None and q.source_scope is not None and self.writer.leaf_current(sid):
            bound=q.source_scope._selected
            current=bool(len(bound)==1 and q.source_scope.resolve_selected(q.core,bound[0][0])is bound[0][1])
            if current and self.writer.writer_active:
                # Actual source-witnessed training can precede stored row creation.
                status,permit=self.writer.qualify_fact(sid)
                if permit is not None:
                    try:authorized=self.writer.current_fact(sid,permit)
                    finally:self.writer.fact_registry.release(permit)
            elif current and q.selected is not None and q.selected.authority and q.fact_permit is not None:
                authorized=self.writer.row_current(q.selected.receipt.row)and self.writer.current_fact(sid,q.fact_permit)
        self.stamp=(q,sid,bool(authorized),bool(out.language_onset),raw.detach().clone())
        return raw # preserve actual unmodified recurrent feature/history
    def decoder(self,vector):
        v=self.original_decoder(vector)
        stamp=self.stamp
        active=bool(stamp and stamp[2]and stamp[3]and self._active()is stamp[0]and stamp[0].event is not None and stamp[0].event.source_id==stamp[1]and stamp[0].lease is not None)
        out=population_gain(v,self.gain)if active else v
        # The same symmetric map is applied to decoder input and local transpose.
        # No expected token is inspected by this operator.
        self.emit(dict(stage="population_gain",source=stamp[1]if stamp else None,training=bool(self.writer.writer_active),onset=stamp[3]if stamp else False,authorized=active,gain=self.gain if active else 1.,kind="feature"if stamp and v.shape==stamp[4].shape and torch.equal(v,stamp[4])else"transpose_or_other",before=tensor(v),after=tensor(out),target_input=False,execution_permitted=False))
        return out
