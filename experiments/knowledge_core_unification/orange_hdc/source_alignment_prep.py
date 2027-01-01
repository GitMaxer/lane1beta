"""Exact current source optional physiological prelude, no output/readout change."""
from contextlib import contextmanager
from unittest.mock import patch
import torch
from proposal import SourceScope
from native_flat_scope import require,t_sha
from native_dht_source_witness import source_proof
class AlignmentPrep:
    def __init__(self,core,bridge,doses,mode):
        require(core is bridge.core and mode in('cue','sham')and type(doses)is dict and all(type(k)is tuple and type(v)is int and 0<=v<=3 for k,v in doses.items()),'explicit bounded source alignment prep')
        self.core=core;self.bridge=bridge;self.doses=doses;self.mode=mode;self.rows=[];self.binding=None
    @contextmanager
    def scope(self):
        c=self.core;b=self.bridge;old_bind=SourceScope.bind_selected;old_prep=c._prepare_language_sequence
        def bind(src,owner,p,selected):
            out=old_bind(src,owner,p,selected)
            if owner is c:self.binding=(src,p,selected,b.active)
            return out
        def prepare(q,*args,**kw):
            call=b.active;sid=None if call is None else call.source_id;proof=source_proof(c,b,self.binding);dose=0;key=None;stimulus=None;norm=None;cosine=None
            if proof is not None:
                source=b.declared[sid];key=source.key+(source.context.literal,source.operation);dose=self.doses.get(key,0)
            if dose:
                require(t_sha(q.detach().float().flatten())==proof['selected_sha'],'actual source alignment cue exact')
                x=q if self.mode=='cue'else torch.roll(q,31,dims=-1);require(abs(float(x.norm())-float(q.norm()))<1e-6,'matched physical cue norm');stimulus=t_sha(x);norm=float(x.norm());cosine=float(torch.nn.functional.cosine_similarity(q,x,dim=0))
                before=c.chemistry.tick;training=c.life.training_active
                try:
                    c.life.training_active=False
                    for _ in range(dose):
                        require(source_proof(c,b,self.binding)==proof,'current exact source before physical alignment tick')
                        c.life.tick(c,x,concepts=kw.get('concepts'),token_event=False,hippocampal_learning_override=False)
                finally:c.life.training_active=training
                require(c.chemistry.tick-before==dose and source_proof(c,b,self.binding)==proof,'exact bounded actual source prelude')
            self.rows.append(dict(source=sid,mode=self.mode,qualified=proof is not None,dose=dose,stimulus_sha=stimulus,stimulus_norm=norm,selected_cue_cosine=cosine))
            return old_prep(q,*args,**kw)
        with patch.object(SourceScope,'bind_selected',bind),patch.object(c,'_prepare_language_sequence',prepare):yield self
