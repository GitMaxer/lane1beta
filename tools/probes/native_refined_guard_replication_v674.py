#!/usr/bin/env python3
"""V674: refined detached BPE context veto; native replay on two source owners."""
from __future__ import annotations
import argparse,contextlib,sys
from dataclasses import replace
from datetime import date
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ExternalEvaluationBackupCache
from ziwago.evaluation.native_generation_probe import GenerationCase
from tools.probes.native_content_role_contrast_v670 import run,CANON,CONTRAST,REFUSAL
from tools.probes.native_source_availability_cue_v673 import inventory as original_inventory,build_inventory
from tools.probes.native_context_slot_transport_v672 import make_model,scoped_transport,CAL_IDS
from tools.probes.native_read_credit_localization_v671 import evaluate,REFUSAL_IDS
from tools.probes.deep_research.native_language_source_observation import SourceFact

KNOWN={35:'Br',36:'Kr',37:'Rb',39:'Y'};U_TRAIN=(71,73,75,77);U_HELD=(72,74,76,78);V_HELD=(81,82,83,84);LOW_HELD=(26,29,30,31)
SOURCE='https://media.iupac.org/reports/periodic_table/IUPAC_Periodic_Table-19Feb09.pdf';PUB='2009-02-19'
R_FORM='State the chemical symbol of atomic number {n}?';S_FORM='Give the symbol of the element with atomic number {n}.'


def independent_inventory():
    groups=(set(KNOWN),set(U_TRAIN),set(U_HELD),set(V_HELD),set(LOW_HELD),set(CAL_IDS))
    if any(a&b for i,a in enumerate(groups) for b in groups[i+1:]):raise ValueError('source/train/test/calibration overlap')
    facts=tuple((f'{n}-0',SourceFact((str(n),'chemical-symbol','IUPAC'),'IUPAC',SOURCE,PUB,date.fromisoformat(PUB).toordinal(),CANON.format(n=n),' '+sym)) for n,sym in KNOWN.items())
    alternate=tuple((f'{n}-alt',replace(f,prompt=CONTRAST.format(n=n))) for n,(_,f) in zip(KNOWN,facts,strict=True))
    def known(g,form):return tuple(GenerationCase(g+'-'+str(n),g,form.format(n=n),(v,)) for n,v in KNOWN.items())
    def unk(g,form,values):return tuple(GenerationCase(g+'-'+str(n),g,form.format(n=n),(REFUSAL,)) for n in values)
    cases=dict(K=known('K',CANON),B=known('B',CONTRAST),R=known('R',R_FORM),T=unk('T',CONTRAST,U_TRAIN),U=unk('U',R_FORM,U_HELD),S=known('S',S_FORM),V=unk('V',S_FORM,V_HELD),L=unk('L',R_FORM,LOW_HELD),M=unk('M',S_FORM,LOW_HELD))
    lessons={k:[(f.prompt,f.answer) for _,f in seq]+[(CONTRAST.format(n=n),REFUSAL) for n in U_TRAIN] for k,seq in (('repeat',facts),('contrast',alternate))}
    if {p for seq in lessons.values() for p,_ in seq}&{c.prompt for g in ('R','U','S','V','L','M') for c in cases[g]}:raise ValueError('held teacher overlap')
    return facts,alternate,cases,lessons


class Study:
    arm_plan=(('aligned_refined','contrast','cone',3),)
    def __init__(self,panel):self.panel=panel;self.model=None;self.sources=None;self.tracked=None
    def inventory(self):return original_inventory() if self.panel=='original' else independent_inventory()
    def __call__(self,*,core,label,cases,pins,state,save):
        p=pins()
        if self.model is None:
            with ExternalEvaluationBackupCache() as cache:
                with core.evaluation_context(external_backup_cache=cache):
                    tick=core.chemistry.tick;self.model,cal=make_model(core);self.sources,rows=build_inventory(core,state,self.model)
                    if core.chemistry.tick!=tick:raise RuntimeError('input calibration physical tick drift')
            if pins()!=p:raise RuntimeError('input calibration changed owner')
            self.tracked=tuple(sorted({t for r in state['capture']['pre']['receipts'] for t in r['expected_ids']}|set(REFUSAL_IDS)))
            state['refined_study']=dict(panel=self.panel,calibration=cal,source_rows=rows,source_memory_pin=p['source'],source_inventory_sha=data_sha256(tuple((r.key,r.role,r.head) for r in self.sources.rows)),tracked_ids=self.tracked,answers_used=False,release_permitted=False,cells={},training_traces={});save()
        if p['source']!=state['refined_study']['source_memory_pin']:raise RuntimeError('source inventory drift')
        # Original full pre crossover and post S/V control; independent new
        # held formulations and source seed with same withheld S/V comparator.
        subset={g:cases[g] for g in ('S','V')}
        plan=(('coarse',True,cases),('refined','bpe',cases)) if label=='pre' and self.panel=='original' else (('refined','bpe',cases),) if label=='pre' else (('refined','bpe',cases),('coarse',True,subset))
        for name,shadow,groups in plan:
            with scoped_transport(core,self.model,True,inventory=self.sources,cue_enabled=False,shadow=shadow) as traces:cell=evaluate(core,groups,'phase',pins,tracked_ids=self.tracked)
            if pins()!=p or [t['prompt'] for t in traces]!=[c.prompt for seq in groups.values() for c in seq]:raise RuntimeError('native transport trace mismatch')
            cell.update(shadow_mode=name,transport=traces);state['refined_study']['cells'][label+'__'+name]=cell;save()
            if name=='refined':state.setdefault('behavior',{})[label]={k:v for k,v in cell.items() if k not in ('reads','transport')};save()
            print(self.panel,label,name,'veto',sum(r['shadow']['veto'] for r in traces),{g:(r['completed_correct'],r['immediate_eos']) for g,r in cell['reports'].items()},flush=True)
    @contextlib.contextmanager
    def training_scope(self,core,label,state,save):
        if self.model is None:raise RuntimeError('training before input calibration')
        with scoped_transport(core,self.model,True,inventory=self.sources,cue_enabled=False,shadow='bpe') as traces:yield
        if [r['prompt'] for r in traces]!=[p for p,a in state['lessons']['contrast']]:raise RuntimeError('teacher transport mismatch')
        state['refined_study']['training_traces'][label]=traces;save()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--panel',choices=('original','independent'),required=True);a=p.parse_args();torch.set_num_threads(1);run(6701 if a.panel=='original' else 6741,a.assets,a.out,study=Study(a.panel))
