"""Historical physical-skill witnesses + current factual source revision.

A previous native CA3 row is an acquired read skill, not a current fact. Keep
its historical source pin; the new query's independent M1 authority is
validated separately. Only on changed source relation and real conflict,
choose an existing compatible physical pole. No answer/token is consulted.
"""
import contextlib
from functools import wraps
import numpy as np
import torch
from ..blue_wave17_hypergraph.native_candidate import req,interact,hasharray,GAIN
from ..blue_wave18_ca3_source_gate.gate import qualify,classify
from ..blue_wave18_ca3_source_gate.compatible import build_bank,select
from .context_reference_lease import ReferenceLease
from .authority import current
from .wave22_class_control import select as class_select

class HistoricalPosterior:
    def __init__(self,codes):self.codes=codes
    def __contains__(self,p):return p in self.codes
    def __getitem__(self,p):
        x=self.codes.visible(p);req(x is not None,'observed historical source cue');return self.codes.source.posterior(x[0]).tolist()

@contextlib.contextmanager
def scoped(core,old_stage,new_stage,mode,receipt,*,witness=None,bank=None,carrier='full'):
    req(mode in ('capture','baseline','qualified','nearest','derange1','class_index'),'revision retrieval control')
    old=old_stage[carrier];code=new_stage[carrier];M0=old_stage['source'];M1=new_stage['source'];L0=old_stage['lease'];L1=new_stage['lease'];historical=M0.model.source_pin
    req(current(L0,M0,L0.source_pin)and current(L1,M1,L1.source_pin),'two separately current authorized sources')
    if mode=='capture':req(M0.owner.digest()==M1.owner.digest(),'historical preflight only')
    else:req(type(L1)is ReferenceLease and L1.parent==L0.digest() and M0.owner.digest()!=M1.owner.digest(),'verified direct M revision lineage')
    C=type(core);R=type(core.dendritic_plateau_readout);clause0=C.compute_clause_attractor_poles;clean0=R.clean_up_stimulus_in_ca3_attractor;stack=[]
    @wraps(clean0)
    def clean(self,q,*a,**kw):
        if self is not core.dendritic_plateau_readout or not stack:return clean0(self,q,*a,**kw)
        prompt,records=stack[-1];x=q.detach().float().cpu().contiguous().numpy().reshape(64).astype(float);y=torch.as_tensor(interact(x,code[prompt][0],GAIN),dtype=q.dtype,device=q.device);out=clean0(self,y,*a,**kw)
        records.append((q.detach().clone(),y.detach().clone(),out[0].detach().clone(),int(getattr(self,'last_top_pole_idx',-1))));return out
    @wraps(clause0)
    def clause(self,prompt,*a,**kw):
        if self is not core or prompt not in code:return clause0(self,prompt,*a,**kw)
        records=[];stack.append((prompt,records))
        try:out=clause0(self,prompt,*a,**kw)
        finally:stack.pop()
        selected=[(raw,y,p,i)for raw,y,p,i in records if len(out)==1 and torch.equal(p,out[0])]
        if len(selected)!=1:receipt.append(dict(prompt=prompt,status='unqualified_multiple',changed=False));return out
        raw,y,p,i=selected[0];pole=p.detach().cpu().numpy().reshape(64);psha=hasharray(pole);key=code.visible(prompt)[0]
        if mode=='capture':receipt.append(dict(prompt=prompt,index=i,selected_sha=psha,selected=pole.tolist()));return out
        changed_source=not np.array_equal(M0.posterior(key),M1.posterior(key));decision=None;state='protected_source_no_change';distance=None;actual=out[0];chosen=i
        if changed_source:
            posterior=M1.posterior(key);state,distance=classify(witness,i,psha,posterior,historical)
            if mode!='baseline':decision=(class_select if mode=='class_index' else select)(witness,bank,i,psha,posterior,historical,y.detach().cpu().numpy().reshape(64),mode=mode)
            if decision is not None and decision.row is not None:
                z=np.asarray(decision.pole,float);chosen=decision.row;req(hasharray(z)==witness[chosen].pole_sha,'exact historical actual row evidence');actual=torch.as_tensor(z,dtype=out[0].dtype,device=out[0].device)
        changed=not torch.equal(actual,out[0]);receipt.append(dict(prompt=prompt,status=state,index=i,chosen_index=chosen,selected_sha=psha,output_sha=hasharray(actual.detach().cpu().numpy()),changed=changed,source_changed=changed_source,source_distance=distance,intervention=None if decision is None else decision.status,historical_pin=historical,current_pin=M1.model.source_pin,raw_sha=hasharray(raw.detach().cpu().numpy()),presented_sha=hasharray(y.detach().cpu().numpy())));return [actual]if changed else out
    C.compute_clause_attractor_poles=clause;R.clean_up_stimulus_in_ca3_attractor=clean
    try:yield
    finally:C.compute_clause_attractor_poles=clause0;R.clean_up_stimulus_in_ca3_attractor=clean0

def acquire_bank(core,old_stage,training,train_records,*,carrier='full'):
    code=old_stage[carrier];posterior=HistoricalPosterior(code);w=qualify(tuple(r['prompt']for r in training),posterior,train_records,old_stage['source'].model.source_pin);actual=[]
    with scoped(core,old_stage,old_stage,'capture',actual,carrier=carrier):
        for r in training:
            with core.evaluation_context():core.compute_clause_attractor_poles(r['prompt'])
    bank=build_bank(w,actual,old_stage['source'].model.source_pin);return w,bank,actual
