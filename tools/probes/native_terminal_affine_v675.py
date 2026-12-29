#!/usr/bin/env python3
"""Independent V674 replay, current physical train-only terminal repair."""
from __future__ import annotations
import argparse,sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ExternalEvaluationBackupCache
from tools.probes.native_refined_guard_replication_v674 import Study,independent_inventory
from tools.probes.native_content_role_contrast_v670 import run
from tools.probes.native_context_slot_transport_v672 import scoped_transport
from tools.probes.native_read_credit_localization_v671 import evaluate
from tools.probes.native_source_margin_v596 import capture_sequence
from tools.probes.native_full_vocab_retention import training_arrays,digest
from tools.probes.native_margin_geometry_v597 import save_features
from tools.probes.deep_research.native_source_state_admission import eventful_keys,full_source_gaps,source_state_admission
from tools.probes.deep_research.native_terminal_affine import bounded_affine_delta

@dataclass(frozen=True)
class Lesson:
    key:tuple
    prompt:str
    answer:str
    def digest(self):return data_sha256(('refusal lesson, not source observation',self.key,self.prompt,self.answer))

class TerminalStudy(Study):
    def __init__(self,out):super().__init__('independent');self.out=out
    def __call__(self,*,core,label,cases,pins,state,save):
        if label=='pre':
            super().__call__(core=core,label=label,cases=cases,pins=pins,state=state,save=save)
            return
        loop=core.spiking_language_loop;W=loop.w_projector;eos=loop.token_to_col[core.eos_token_id];ids=tuple(sorted(core._id_to_token_raw));anchor=pins();nonW=digest(core,omit_W=True)
        facts,alt,_,_=independent_inventory()
        train=[('K',key,f) for key,f in facts]+[('B',key,f) for key,f in alt]+[('T',c.case_id,Lesson((c.case_id,),c.prompt,c.accepted[0])) for c in cases['T']]
        if {f.prompt for _,_,f in train}&{c.prompt for g in ('R','S','U','V','L','M') for c in cases[g]}:raise RuntimeError('held teacher overlap')
        records=[];groups=[]
        with ExternalEvaluationBackupCache() as cache:
            for g,key,f in train:
                with scoped_transport(core,self.model,True,inventory=self.sources,cue_enabled=False,shadow='bpe'):
                    xs,ys,r=capture_sequence(core,f,ids,cache,query_mode='phase',max_teacher_positions=8)
                if pins()!=anchor:raise RuntimeError('current teacher capture drift')
                r.update(key=key,lesson_kind=g,physical_source_record=g!='T')
                records.append((xs,ys,r));groups.extend([g]*len(ys))
        X,Y=training_arrays(records);rr=[r for _,_,r in records];y=torch.tensor([loop.token_to_col[t] for t in Y]);C,R=full_source_gaps(W,X,y,eos)
        budget=sum(r['local']['actual_eos_norm'] for r in state['arms'][label]['local_receipts'] if r['local'] is not None)
        terminal=dict(training_only=True,heldout_not_used_for_fit=True,groups=groups,receipts=rr,keys=eventful_keys(rr),expected_positions=sum(len(r['expected_ids']) for r in rr),capture_ticks=sum(r['physical_ticks'] for r in rr),
                      archive=save_features(self.out.with_name(self.out.stem+'-current-teacher.npz'),X,Y,rr,anchor['weights']['projector']),anchor=anchor,content=C.tolist(),role=R.tolist(),budget=budget,arms={},release_permitted=False)
        state['terminal_study']=terminal;save()
        # Predeclare two fitted directions: all train roles; known roles only
        # while maintaining already-positive refusal CONTINUE (no held-out labels).
        allrows=np.ones(len(Y),dtype=bool)
        known=np.array([g!='T' for g in groups]);stop=np.array([t==core.eos_token_id for t in Y]);selected=known|(~stop&(R.numpy()>0))
        configs=(('all_train_roles',allrows),('known_roles_protect_continue',selected))
        candidates={};old=W[:,eos].clone()
        if len(Y)==terminal['expected_positions']:
            for name,mask in configs:
                delta,cert=bounded_affine_delta(X.numpy()[mask],stop[mask],R.numpy()[mask],np.full(mask.sum(),.05),budget)
                term=dict(mask=mask.tolist(),floor=.05,solver=cert)
                terminal['arms'][name]=term;save()
                if delta is not None:
                    rounded=(old+torch.as_tensor(delta,dtype=old.dtype,device=old.device))-old
                    after=R.numpy()+np.where(stop,1.,-1.)*(X.double().numpy()@rounded.double().cpu().numpy())
                    term.update(rounded_delta=rounded.cpu().tolist(),rounded_norm=float(rounded.double().norm()),rounded_role=after.tolist(),rounded_shortfall=float(np.max(.05-after[mask])))
                    if term['rounded_norm']<=budget+1e-7 and term['rounded_shortfall']<=1e-6:candidates[name]=rounded
        else:terminal['hold']='missing actual train teacher positions'
        save()
        # All candidate choices sealed before post candidate free evaluation.
        terminal['fitted_candidates']=list(candidates);save()
        print('current teacher',len(Y),terminal['expected_positions'],'budget',budget,'qualified',list(candidates),flush=True)
        super().__call__(core=core,label=label,cases=cases,pins=pins,state=state,save=save)
        base=state['capture']['pre'];t=lambda a:torch.tensor(a,dtype=torch.float64)
        try:
            for name,delta in candidates.items():
                with torch.no_grad():W[:,eos].copy_(old+delta)
                p=pins()
                if digest(core,omit_W=True)!=nonW or p['source']!=anchor['source']:raise RuntimeError('non-EOS owner changed')
                # Actual independent recapture, not estimated frozen margins.
                rec=[]
                with ExternalEvaluationBackupCache() as cache:
                    for key,f in facts:
                        xs,ys,r=capture_sequence(core,f,ids,cache,query_mode='phase');r['key']=key;rec.append((xs,ys,r))
                        if pins()!=p:raise RuntimeError('post correction source drift')
                xx,yy=training_arrays(rec);receipts=[a[2] for a in rec];cc,role=full_source_gaps(W,xx,torch.tensor([loop.token_to_col[v] for v in yy]),eos)
                gate=source_state_admission(base['keys'],t(base['content']),t(base['role']),eventful_keys(receipts),cc,role,eos_token=core.eos_token_id)
                with scoped_transport(core,self.model,True,inventory=self.sources,cue_enabled=False,shadow='bpe') as traces:cell=evaluate(core,cases,'phase',pins,tracked_ids=self.tracked)
                if pins()!=p:raise RuntimeError('free behavior owner drift')
                terminal['arms'][name].update(source_gate=gate,source_capture=dict(receipts=receipts,content=cc.tolist(),role=role.tolist(),archive=save_features(self.out.with_name(self.out.stem+'-'+name+'.npz'),xx,yy,receipts,p['weights']['projector'])),cell=cell,transport=traces)
                save()
                print(name,'gate',gate['admitted'],{g:r['completed_correct'] for g,r in cell['reports'].items()},flush=True)
                with torch.no_grad():W[:,eos].copy_(old)
                if pins()!=anchor:raise RuntimeError('exact W rollback failed')
                terminal['arms'][name]['anchor_restored']=True;save()
        finally:
            with torch.no_grad():W[:,eos].copy_(old)
            if pins()!=anchor:raise RuntimeError('terminal correction rollback failed')
        terminal['anchor_restored']=True;save()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);run(6741,a.assets,a.out,study=TerminalStudy(a.out))
