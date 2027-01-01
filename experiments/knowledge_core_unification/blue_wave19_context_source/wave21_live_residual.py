"""Causal past-only common-mode residual W credit, not input suppression.

The native decision and representation/synaptic learning remain stock. Only
last local readout rank-one update feature is changed. Full-vocab error and
norm are unchanged. Past actual ONSET reads estimate one direction; no held
or target assignment contributes to it. STOP is byte-pass-through.
"""
import argparse,contextlib,json,weakref
from pathlib import Path
from functools import wraps
import numpy as np
import torch
import ziwago.cortex.spiking_language as sl
from .wave21_credit_residual import transform
from . import wave21_native
from ..blue_wave18_ca3_source_gate.gate import require

@contextlib.contextmanager
def scoped(mode,seed,path,*,fraction=.75):
    require(mode in ('residual','angle_sham')and 0<fraction<1,'fixed residual candidate');learn0=sl.SpikingLanguageLoop.learn;update0=sl._update_projector;history=weakref.WeakKeyDictionary();stack=[];rng=np.random.default_rng(seed+519)
    with path.open('w')as stream:
        @wraps(learn0)
        def learn(self,out,target_token,token_ids=None,task_modulation=1.,modulators=None):
            stack.append((self,bool(getattr(out,'language_onset',False))))
            try:return learn0(self,out,target_token,token_ids,task_modulation,modulators)
            finally:stack.pop()
        @wraps(update0)
        def update(weights,features,error,gain,**kw):
            if not stack:return update0(weights,features,error,gain,**kw)
            self,phase=stack[-1]
            if weights is not self.w_projector:return update0(weights,features,error,gain,**kw)
            if self not in history:history[self]=[np.zeros(features.numel()),0]
            hist=history[self];read=features.detach().float().cpu().contiguous().numpy().astype(float);norm=float(np.linalg.norm(read));new=features;angle=0.;status='stop_or_warmup'
            if phase and hist[1]>=8 and norm>1e-12 and kw.get('optimizer','sgd')=='sgd' and kw.get('weight_decay',0.)==0.:
                x,angle=transform(read,hist[0],fraction,rng if mode=='angle_sham'else None);new=torch.as_tensor(x,dtype=features.dtype,device=features.device);status='residualized';require(abs(float(new.norm())-float(features.norm()))<1e-5,'local actual read norm matched')
            out=update0(weights,new,error,gain,**kw)
            if phase and norm>1e-12:hist[0]+=read/norm;hist[1]+=1
            stream.write(json.dumps(dict(status=status,phase=phase,previous_onset_count=hist[1]-int(phase and norm>1e-12),angle=angle,stock_norm=float(features.norm()),new_norm=float(new.norm()),expected_stock_rank1=float(features.norm()*error.norm())*float(gain),candidate_raw=float(out[0]),applied=float(out[1])),allow_nan=False,separators=(',',':'))+'\n');stream.flush();return out
        sl.SpikingLanguageLoop.learn=learn;sl._update_projector=update
        try:yield
        finally:sl.SpikingLanguageLoop.learn=learn0;sl._update_projector=update0

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--trace',type=Path,required=True);p.add_argument('--credit',type=Path,required=True);p.add_argument('--mode',choices=('residual','angle_sham'),required=True);p.add_argument('--adaptive-dose',action='store_true');p.add_argument('--fraction',type=float,default=.75);a=p.parse_args()
 with scoped(a.mode,a.seed,a.credit,fraction=a.fraction):wave21_native.run(a.seed,a.assets,a.out,a.trace,balanced=True,gate_only=True,adaptive_dose=a.adaptive_dose)
