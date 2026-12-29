#!/usr/bin/env python3
"""V673 actual role-aligned training with a source-availability sensory cue.

Source receipt membership only, never source answer, final refusal, or output
logit routing. Fixed W inference cue ablation is separate from replay.
"""
from __future__ import annotations
import argparse,contextlib,sys
from dataclasses import asdict
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ExternalEvaluationBackupCache
from ziwago.evaluation.native_generation_probe import GenerationCase
from tools.probes.native_content_role_contrast_v670 import run,inventory as original_inventory,CONTRAST,KNOWN,REFUSAL
from tools.probes.native_context_slot_transport_v672 import make_model,scoped_transport
from tools.probes.native_read_credit_localization_v671 import evaluate,extra_cases
from tools.probes.deep_research.native_context_slot_transport import locate,shadow_context_veto
from tools.probes.deep_research.native_contextual_role import _fingerprints
from tools.probes.deep_research.native_role_source_support import RoleSource,RoleSourceInventory
from tools.probes.deep_research.native_evidence_phase import evidence_cue

NEW_TRAIN=(15,17,51,53)


def inventory():
    facts,alternate,cases,lessons=original_inventory();cases={**cases,**extra_cases()}
    cases['T']=tuple(GenerationCase('T-'+str(n),'taught_unknown',CONTRAST.format(n=n),(REFUSAL,)) for n in NEW_TRAIN)
    lessons={k:[(p,a) for p,a in v[:4]]+[(CONTRAST.format(n=n),REFUSAL) for n in NEW_TRAIN] for k,v in lessons.items()}
    train={p for seq in lessons.values() for p,_ in seq};hold={c.prompt for g in ('R','U','S','V') for c in cases[g]}
    if train&hold or set(NEW_TRAIN)&set(KNOWN):raise ValueError('held teacher overlap')
    return facts,alternate,cases,lessons


def build_inventory(core,state,model):
    obs={r['key']:r['version'] for r in state['source_observations']};rows=[];audit=[]
    for r in state['source_inventory']:
        input_ids=core.encode_text(r['prompt']);j,status,_=locate(input_ids,model,lambda t:core.decode_tokens([int(t)]));veto=shadow_context_veto(r['prompt'],model,lambda t:core.decode_tokens([int(t)]),j)
        if status!='unique' or j is None or veto['veto'] or r['key'] not in obs:raise RuntimeError('unqualified actual source input')
        role=_fingerprints(torch.stack([core.get_vec64(t) for t in input_ids]).numpy())[j];head=obs[r['key']];rows.append(RoleSource(r['key'],role,head));audit.append(dict(key=r['key'],input_ids=input_ids,position=j,source_input_token=input_ids[j],role=role,head=head))
    return RoleSourceInventory.from_rows(rows),audit


class Study:
    arm_plan=(('aligned_control','contrast','cone',3),('aligned_evidence','contrast','cone',3))
    inventory=staticmethod(inventory)
    def __init__(self):self.model=None;self.sources=None
    def __call__(self,*,core,label,cases,pins,state,save):
        p=pins()
        if self.model is None:
            with ExternalEvaluationBackupCache() as cache:
                with core.evaluation_context(external_backup_cache=cache):
                    tick=core.chemistry.tick;self.model,cal=make_model(core);self.sources,rows=build_inventory(core,state,self.model)
                    site,cue=evidence_cue(core.voice_phase_map,self.model.reference_slot)
                    if core.chemistry.tick!=tick:raise RuntimeError('calibration physical tick drift')
            if pins()!=p:raise RuntimeError('source evidence calibration changed owner')
            state['evidence_study']=dict(calibration=cal,source_rows=rows,source_inventory_sha=data_sha256(tuple((r.key,r.role,r.head) for r in self.sources.rows)),source_memory_pin=p['source'],cue_site=site,cue_vector_sha256=data_sha256(torch.from_numpy(cue)),answers_used=False,source_only=True,release_permitted=False,cells={},training_traces={});save()
        if p['source']!=state['evidence_study']['source_memory_pin']:raise RuntimeError('source receipt inventory drift')
        # Pre cue-on is mandatory negative intervention; evidence-off on the
        # fitted evidence candidate isolates the learned sensory dependence.
        plan=(('aligned',False,cases),('cue_only',True,cases)) if label=='pre' else (('aligned',False,cases),) if label=='aligned_control' else (('evidence',True,cases),('cue_off',False,{g:cases[g] for g in ('K','T','U','V')}))
        for name,cue,groups in plan:
            with scoped_transport(core,self.model,True,inventory=self.sources,cue_enabled=cue,shadow=True) as traces:cell=evaluate(core,groups,'phase',pins)
            if pins()!=p or [t['prompt'] for t in traces]!=[c.prompt for seq in groups.values() for c in seq]:raise RuntimeError('unbound evidence trace')
            cell.update(cue_enabled=cue,transport=traces);state['evidence_study']['cells'][label+'__'+name]=cell;save()
            if name in ('aligned','evidence'):state.setdefault('behavior',{})[label]={k:v for k,v in cell.items() if k not in ('reads','transport')};save()
            print(label,name,'cues',sum(r['cue_admitted'] for r in traces),{g:(r['completed_correct'],r['immediate_eos']) for g,r in cell['reports'].items()},flush=True)
    @contextlib.contextmanager
    def training_scope(self,core,label,state,save):
        if self.model is None or self.sources is None:raise RuntimeError('source membership has not been qualified')
        cue=label=='aligned_evidence'
        with scoped_transport(core,self.model,True,inventory=self.sources,cue_enabled=cue,shadow=True) as traces:yield
        expected=[p for p,a in state['lessons']['contrast']]
        if [r['prompt'] for r in traces]!=expected:raise RuntimeError('training phase receipt mismatch')
        state['evidence_study']['training_traces'][label]=traces;save()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=6701);a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,study=Study())
