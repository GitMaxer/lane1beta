"""Wave18E: native source-compatible bank reranking, not an external generator.

Reuse exact Wave18D trained owner reconstruction; observed sources/physical row
witnesses are the only authority for a rerank. Repeated live preflight verifies
row copies; frozen owner rollback and full native decoder apply to every arm.
Only the conflicting 6 source cases should be modified on seed11213.
"""
import argparse,contextlib
from functools import wraps
from pathlib import Path
import numpy as np
import torch
from . import native_repair as base
from .compatible import build_bank,select
from .gate import classify
from ..blue_wave17_hypergraph.native_candidate import req,interact,unit,hasharray,GAIN

MODES=('baseline','qualified','derange1','derange2','nearest')
def make_scope():
    actual_final=[]
    @contextlib.contextmanager
    def scope(core,codes,posterior,model,owner,witness,mode,receipt,rotation=None):
        # First call only is the actual final CA3 preflight. Existing stock
        # class wrapper collects actual selected 64D rows without modifying.
        if rotation is None:
            req(mode=='baseline','final preflight before bank')
            with base_original(core,codes,posterior,model,owner,witness,mode,receipt):yield
            actual_final.extend(receipt);return
        bank=build_bank(witness,actual_final,model.source_digest)
        C=type(core);R=type(core.dendritic_plateau_readout)
        clause0=C.compute_clause_attractor_poles;clean0=R.clean_up_stimulus_in_ca3_attractor
        stack=[]
        @wraps(clean0)
        def clean(self,q,*a,**kw):
            if self is not core.dendritic_plateau_readout or not stack:return clean0(self,q,*a,**kw)
            prompt,records=stack[-1];x=q.detach().float().cpu().contiguous().numpy().reshape(64).astype(float)
            y=torch.as_tensor(interact(x,codes[prompt][0],GAIN),dtype=q.dtype,device=q.device)
            result=clean0(self,y,*a,**kw)
            records.append((y.detach().clone(),result[0].detach().clone(),int(getattr(self,'last_top_pole_idx',-1))))
            return result
        @wraps(clause0)
        def clause(self,prompt,*a,**kw):
            if self is not core or prompt not in codes:return clause0(self,prompt,*a,**kw)
            records=[];stack.append((prompt,records))
            try:out=clause0(self,prompt,*a,**kw)
            finally:stack.pop()
            matches=[(y,p,i)for y,p,i in records if len(out)==1 and torch.equal(p,out[0])]
            if len(matches)!=1:
                receipt.append(dict(prompt=prompt,status='unqualified_multiple',changed=False));return out
            y,p,i=matches[0]
            x=p.detach().float().cpu().contiguous().numpy().reshape(64).astype(float);raw=y.detach().float().cpu().numpy().reshape(64).astype(float)
            decision=None;status='unqualified';distance=None;chosen=i
            if model.current(owner):
                status,distance=classify(witness,i,hasharray(x),posterior[prompt],model.source_digest)
                if mode!='baseline':
                    decision=select(witness,bank,i,hasharray(x),posterior[prompt],model.source_digest,raw,mode=mode)
            # A row selection must still be a live observed copy. Validate against
            # current physical source row by retrieving the exact native bank row.
            # No foreign pole or derived class vector is accepted. Owner is frozen
            # by the outer evaluator, whose exact whole-state pin verifies no writes.
            actual=out[0]
            if decision is not None and decision.row is not None:
                chosen=decision.row;z=np.asarray(decision.pole,dtype=float)
                req(hasharray(z)==witness[chosen].pole_sha,'candidate bank hash')
                actual=torch.as_tensor(z,dtype=out[0].dtype,device=out[0].device)
            changed=not torch.equal(actual,out[0])
            receipt.append(dict(prompt=prompt,index=i,chosen_index=chosen,selected_sha=hasharray(x),
                output_sha=hasharray(actual.detach().cpu().numpy()),incoming_sha=hasharray(raw),status=status,
                intervention=None if decision is None else decision.status,source_distance=distance,
                compatibility_distance=None if decision is None else decision.distance,
                selection_similarity=None if decision is None else decision.similarity,changed=changed,
                original_ca3_selection_retained_for_telemetry=True))
            return [actual] if changed else out
        C.compute_clause_attractor_poles=clause;R.clean_up_stimulus_in_ca3_attractor=clean
        try:yield
        finally:C.compute_clause_attractor_poles=clause0;R.clean_up_stimulus_in_ca3_attractor=clean0
    return scope

base_original=base.post_scope
def run(seed,assets,out):
    old_modes=base.ARMS;old_scope=base.post_scope
    base.ARMS=MODES;base.post_scope=make_scope()
    try:base.run(seed,assets,out)
    finally:base.ARMS=old_modes;base.post_scope=old_scope

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.seed,a.assets,a.out)
