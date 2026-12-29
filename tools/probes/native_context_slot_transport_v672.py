#!/usr/bin/env python3
"""V672 actual fixed-owner sensory slot transport, input-only calibration."""
from __future__ import annotations
import argparse,contextlib,sys
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ExternalEvaluationBackupCache
from ziwago.cognition.language import query_preparation as qp
from tools.probes.native_content_role_contrast_v670 import run,CANON,CONTRAST,KNOWN,UNKNOWN_TRAIN,UNKNOWN_TEST
from tools.probes.native_read_credit_localization_v671 import evaluate,extra_cases,NEW_UNKNOWN
from tools.probes.deep_research.native_context_slot_transport import fit_context_slot,locate,transport_residual

CAL_IDS=(41,43,47)
CAL_FORMS=(CANON,CONTRAST,'Identify element {n}.','Identify atomic number {n}.','What is atomic number {n}?')
CONTROLS=(('new_value','Check atomic number 53?'),('new_context','Report element 59.'),('wrong_type','What is atomic number blue?'),('ambiguous','Element 41? Check atomic number 53?'),('two_contexts','For element 41, report atomic number 53.'),('bare_number','What is number 53?'),('missing','Which symbol is available?'),('different_width','What is atomic number 123456789?'))


def make_model(core):
    phase=core.voice_phase_map;active=torch.nonzero(phase['rms']>0).flatten().tolist()
    if len(active)!=1:raise RuntimeError('unexpected phase inventory')
    if set(CAL_IDS)&(set(KNOWN)|set(UNKNOWN_TRAIN)|set(UNKNOWN_TEST)|set(NEW_UNKNOWN)):raise RuntimeError('calibration filler overlap')
    rows=[tuple(tuple(core.encode_text(f.format(n=n))) for n in CAL_IDS) for f in CAL_FORMS]
    model=fit_context_slot(rows,lambda t:core.decode_tokens([int(t)]),active[0])
    controls=[]
    for key,prompt in CONTROLS:
        ids=core.encode_text(prompt);j,status,n=locate(ids,model,lambda t:core.decode_tokens([int(t)]))
        controls.append(dict(key=key,prompt=prompt,ids=ids,position=j,status=status,matches=n,selected_text=core.decode_tokens([ids[j]]) if j is not None else None))
    return model,dict(calibration_forms=CAL_FORMS,calibration_ids=CAL_IDS,calibration_token_rows=rows,model=asdict(model),control_results=controls,phase_sha=data_sha256(phase),training_inputs_only=True,answers_used=False)


@contextlib.contextmanager
def scoped_transport(core,model,enabled,*,inventory=None,cue_enabled=False,shadow=False):
    original=qp.prepare_ordered_residual_input;old_phase=qp.phase_innovations;records=[]
    def prepare(owner,prompt,native,*,token_ids=None,phase=None,event_aligned=False):
        if owner is not core:raise RuntimeError('foreign owner')
        if phase is None:return original(owner,prompt,native,token_ids=token_ids,phase=phase,event_aligned=event_aligned)
        if event_aligned or set(phase)!={'center','rms'} or getattr(core,'voice_detail_basis',None) is not None:raise RuntimeError('unqualified phase or detail path')
        ids=list(token_ids if token_ids is not None else owner.encode_text(prompt));j,status,count=locate(ids,model,lambda t:owner.decode_tokens([int(t)]))
        veto=None
        if shadow:
            if shadow=='bpe':
                from tools.probes.deep_research.native_context_slot_transport import shadow_bpe_context_veto
                from ziwago.app.tokenizer import _worker_bpe_state,_bpe_encode_piece,_GPT2_PAT
                vocab,merges,_=_worker_bpe_state();private_cache={}
                def detached_encode(text):return [i for piece in _GPT2_PAT.findall(' '+text.strip()) for i in _bpe_encode_piece(piece,vocab,merges,private_cache)]
                veto=shadow_bpe_context_veto(prompt,model,detached_encode,lambda t:owner.decode_tokens([int(t)]),j)
            elif shadow is True:
                from tools.probes.deep_research.native_context_slot_transport import shadow_context_veto
                veto=shadow_context_veto(prompt,model,lambda t:owner.decode_tokens([int(t)]),j)
            else:raise ValueError('unknown shadow intervention')
            if veto['veto']:j=None;status='shadow_veto'
        entry=dict(prompt=prompt,prompt_ids=ids,enabled=enabled,status=status,match_count=count,resolved_position=j,reference_slot=model.reference_slot,actual_token=(ids[j] if j is not None else None))
        if veto is not None:entry['shadow']=veto
        def aligned(values,state):
            stock,shift=old_phase(values,state);mapped=model.reference_slot+shift;new,changed=transport_residual(values,state,model,j,stock,shift) if enabled else (stock,False)
            if len(values)!=len(ids):raise RuntimeError('hidden input transport detected')
            entry.update(stock_shift=int(shift),stock_position=int(mapped),stock_token=(ids[mapped] if 0<=mapped<len(ids) else None),changed=changed,stock_residual_sha256=data_sha256(torch.as_tensor(stock)),actual_residual_sha256=data_sha256(torch.as_tensor(new)))
            if inventory is not None:
                from tools.probes.deep_research.native_evidence_phase import inject_evidence,evidence_cue
                support=inventory.observe_role(values,j,local_status=status)
                admitted=bool(cue_enabled and support['status'] in ('unobserved','conflicting'))
                before=data_sha256(torch.as_tensor(new));new,shift=inject_evidence(new,shift,state,model.reference_slot,admitted=admitted)
                site,vector=evidence_cue(state,model.reference_slot)
                entry.update(source_support=support,cue_enabled=cue_enabled,cue_admitted=admitted,cue_site=site,cue_vector_sha256=data_sha256(torch.from_numpy(vector)),aligned_residual_sha256=before,actual_residual_with_cue_sha256=data_sha256(torch.as_tensor(new)))
            # Keep original shift for downstream detail timing; this fixture has no detail basis.
            return new,shift
        qp.phase_innovations=aligned
        try:raw,report=original(owner,prompt,native,token_ids=ids,phase=phase,event_aligned=event_aligned)
        finally:qp.phase_innovations=old_phase
        if 'stock_shift' not in entry:raise RuntimeError('missing actual phase computation')
        entry.update(ordered_input_sha256=data_sha256(raw),native_pole_sha256=data_sha256(native),sensory_ids=report['sensory_ids']);records.append(entry)
        return raw,report
    qp.prepare_ordered_residual_input=prepare
    try:yield records
    finally:qp.prepare_ordered_residual_input=original;qp.phase_innovations=old_phase


class Study:
    arm_plan=(('contrast_cone','contrast','cone',1),)
    def __init__(self):self.model=None
    def __call__(self,*,core,label,cases,pins,state,save):
        all_cases={**cases,**extra_cases()};p=pins()
        if self.model is None:
            with ExternalEvaluationBackupCache() as cache:
                with core.evaluation_context(external_backup_cache=cache):
                    tick=core.chemistry.tick;self.model,cal=make_model(core)
                    if core.chemistry.tick!=tick:raise RuntimeError('calibration advanced physical clock')
            if pins()!=p:raise RuntimeError('calibration changed native owner')
            state['transport_study']=dict(calibration=cal,cells={},release_permitted=False);save()
        # Matched frozen owner off/on/off with repeat of canonical and both old held roles.
        for arm,groups in (('off',all_cases),('on',all_cases),('off_repeat',{g:all_cases[g] for g in ('K','R','U')})):
            with scoped_transport(core,self.model,arm=='on') as traces:cell=evaluate(core,groups,'phase',pins)
            expected=[c.prompt for seq in groups.values() for c in seq]
            if [r['prompt'] for r in traces]!=expected or pins()!=p:raise RuntimeError('unbound input transport or owner mutation')
            cell.update(transport=traces,transport_enabled=arm=='on');state['transport_study']['cells'][label+'__'+arm]=cell;save()
            if arm=='off':state.setdefault('behavior',{})[label]={k:v for k,v in cell.items() if k not in ('reads','transport')};save()
            if arm=='off_repeat':
                before=state['transport_study']['cells'][label+'__off'];need=all(cell['reports'][g]['rows']==before['reports'][g]['rows'] and cell['reads'][g]==before['reads'][g] for g in groups)
                if not need:raise RuntimeError('off repeat raw/feature parity failed')
                cell['off_repeat_exact']=True;save()
            print(label,arm,'changed',sum(t['changed'] for t in traces),{g:(r['completed_correct'],r['immediate_eos']) for g,r in cell['reports'].items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=6701);a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,study=Study())
