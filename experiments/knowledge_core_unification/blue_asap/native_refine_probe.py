"""Bounded exploratory physical second wave. Existing life.present API only.
This is a fixed-operation prospective diagnostic, not adaptive semantic qualification.
The 256D HKB tile is a compatibility cue, not proven learned native coordinates.
"""
from contextlib import contextmanager
from copy import copy
from pathlib import Path
import argparse,json,random
from time import perf_counter_ns
import numpy as np
import torch
import torch.nn.functional as F
from experiments.knowledge_core_unification.decoupled_hdc_zap import native_audit as u
from experiments.knowledge_core_unification.decoupled_hdc_zap.native import digest,select_hypothesis
from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.organism.evaluation_ownership import require_evaluation_access
try: from .mesh_wave_session import Session,Wave
except ImportError: from mesh_wave_session import Session,Wave


def physical_chemistry(owner):
    z=owner.chemistry
    return {'atp_mean':float(z.zone_atp.mean()),'ado_mean':float(z.zone_ado.mean()),'da':float(z.s.da),'ne':float(z.s.ne),'ht':float(z.s.ht)}

def same_angle_sham(x,actual):
    n=x.norm(); m=actual.norm()
    if n<=1e-12 or m<=1e-12: return actual.clone()
    axis=x/n; parallel=(actual@axis)*axis; residual=actual-parallel
    # Reflect the orthogonal component: same norm and cosine, different direction.
    return parallel-residual

@contextmanager
def scoped_refinement(owner,provider,key,mode,records):
    C=type(owner); original=C._present_language_window
    def wrapped(self,x,*,concepts,cortical_learning,hippocampal_learning,dwell_value_signal,min_dwell,extra_windows):
        if self is not owner or cortical_learning is not False or hippocampal_learning is True:
            return original(self,x,concepts=concepts,cortical_learning=cortical_learning,hippocampal_learning=hippocampal_learning,dwell_value_signal=dwell_value_signal,min_dwell=min_dwell,extra_windows=extra_windows)
        require_evaluation_access(self)
        if getattr(self,'learning_enabled',True) or getattr(self,'_evaluation_depth',0)<=0:
            raise RuntimeError('strict read-only evaluation owner required')
        if extra_windows: raise ValueError('do not stack existing recovery budget')
        before_chem=physical_chemistry(self); before_ns=perf_counter_ns()
        first=original(self,x,concepts=concepts,cortical_learning=False,hippocampal_learning=hippocampal_learning,dwell_value_signal=dwell_value_signal,min_dwell=min_dwell,extra_windows=0)
        frames=tuple(first.zone_event_frames)
        if not frames: raise RuntimeError('missing native physical frames')
        row=dict(before_chem=before_chem,first_chem=physical_chemistry(self),first_ns=perf_counter_ns()-before_ns,first_spikes=sum(int(torch.count_nonzero(f.spikes_by_zone)) for f in frames),first_ticks=[int(f.tick_id) for f in frames],first_frames=[digest(f.spikes_by_zone) for f in frames],first_input=digest(x),first_event=any(bool(self.spiking_language_loop._final_zonal_source_mask(f).any()) for f in frames),mode=mode)
        # Every arm computes same read-side candidate; no correct token read.
        # HKB provider uses authored fixture positions and frozen bootstrap, not autonomous language understanding.
        panel=provider(u.prompt(key),x.detach().clone(),self)
        chosen,status=select_hypothesis(panel) if panel is not None else (None,'no_panel')
        packet=next((p for p in panel.packets if p.record_id==chosen),None) if panel is not None else None
        row.update(read_calls=0 if panel is None else panel.operator_calls,selection=status)
        candidate=x.detach().clone()
        if packet is not None:
            # Select first nonzero 64D tile, independent of any answer.
            tile=next((p for p in packet.payload.reshape(-1,64) if np.linalg.norm(p)>1e-12),None)
            if tile is not None:
                cue=torch.as_tensor(np.array(tile,copy=True),device=x.device,dtype=x.dtype)
                candidate=F.normalize(cue,dim=0)*x.norm()
                row['tile']=digest(cue)
        row['candidate']=digest(candidate)
        if mode=='stop': records.append(row); return first
        second_input=x if mode=='reread' else candidate if mode=='hkb_tile' else same_angle_sham(x,candidate)
        if str(self.chemistry.phase)!='awake': raise RuntimeError('unqualified phase')
        # Explicit continuation of the same token; no second decode, no token onset.
        second_ns=perf_counter_ns()
        second=self.life.present(self,second_input,concepts=concepts,plastic_override=False,hippocampal_learning_override=False,dwell_value_signal=None,token_event_at_start=False,dwell_refractory_continuation=False)
        second_frames=tuple(second.zone_event_frames)
        session=Session(str(self.seed),'same-token-physical-window',len(records),len(frames)+len(second_frames))
        for seg in (frames,second_frames):
            if not seg: raise RuntimeError('empty actual window')
            session.add(Wave(str(self.seed),'same-token-physical-window',len(records),int(seg[0].tick_id)-1,int(seg[-1].tick_id),seg))
        output=session.finish(second)
        total=len(frames)+len(second_frames)
        output.spike_count_window=torch.cat([first.spike_count_window,second.spike_count_window],dim=0)
        experts={cid:name for w in (first,second) for cid,name in zip(w.active_expert_ids,w.active_expert_names,strict=True)}
        output.active_expert_ids=sorted(experts);output.active_expert_names=[experts[i] for i in output.active_expert_ids]
        for attr in ('combined_spikes','combined_l5_drive','combined_formal_l5_drive','gating_weights'):
            a,b=getattr(first,attr,None),getattr(second,attr,None)
            if isinstance(a,torch.Tensor) and isinstance(b,torch.Tensor): setattr(output,attr,(a*len(frames)+b*len(second_frames))/total)
        output.dwell_telemetry=dict(getattr(second,'dwell_telemetry',{}) or {},actual_ticks=total,blue_refinement_windows=2)
        row.update(second_chem=physical_chemistry(self),second_ns=perf_counter_ns()-second_ns,second_spikes=sum(int(torch.count_nonzero(f.spikes_by_zone)) for f in second_frames),second_ticks=[int(f.tick_id) for f in second_frames],second_frames=[digest(f.spikes_by_zone) for f in second_frames],second_input=digest(second_input),second_norm=float(second_input.norm()),first_norm=float(x.norm()),second_cosine=float(F.cosine_similarity(x,second_input,dim=0)),continuous=True)
        records.append(row);return output
    L=type(owner.spiking_language_loop); predict0=L.predict
    def predict(self,out,ids,mode=None):
        scores=predict0(self,out,ids,mode)
        if self is owner.spiking_language_loop and records:
            records[-1]['full_score_sha']=digest(scores)
            records[-1]['full_scores']=scores.detach().cpu().tolist()
            records[-1]['registered_ids']=list(map(int,ids))
        return scores
    C._present_language_window=wrapped;L.predict=predict
    try:yield
    finally:C._present_language_window=original;L.predict=predict0

def run(root,seed):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    (root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in u.VOCAB}));(root/'merges.txt').write_text('#version: 0.2\n')
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    owner=fixture.owner(seed,root);owner.ba44_syntax_enabled=True;owner.ba44_syntax_gain=float(owner.ba44_syntax_bridge.SNN_SYNTAX_GAIN);owner.life.cfg.ticks_per_token=4;owner.life.cfg.language_full_window=True
    mapping=tuple(map(int,np.random.default_rng(seed+581).permutation([6,7])))
    train=[u._train_lesson(owner,None,'stock',k,mapping,i+1,'A') for i,k in enumerate(u.A_TRAIN*3)]
    cases=[]
    for key in u.A_TRAIN+u.A_HELD:
        pre=capture_native_checkpoint(owner); arms={}
        for mode in ('stop','reread','hkb_tile','matched_sham'):
            provider=u.SourceProvider(owner,seed,'hybrid'); provider.begin(training=False);bank=provider.bank.digest
            records=[]
            with scoped_refinement(owner,provider,key,mode,records): result=u._run_free(owner,None,'stock',key,mapping)
            if capture_native_checkpoint(owner)!=pre or provider.bank.digest!=bank:raise RuntimeError('evaluation mutation')
            if not records: raise RuntimeError('no refinement hook ran')
            arms[mode]=dict(tokens=result['tokens'],eos=result['natural_eos'],exact=result['exact'],finish=result['finish_reason'],ticks=result['ticks'],ca3=result['ca3_query'],expected=result['expected'],records=records,rollback=True)
        anchor=arms['stop']['records'][0]
        for name,a in arms.items():
            r=a['records'][0]
            if a['ca3']!=arms['stop']['ca3'] or any(r[k]!=anchor[k] for k in ('first_ticks','first_frames','first_input','candidate','read_calls','selection','first_spikes','first_chem','before_chem')): raise RuntimeError('first paired state mismatch')
        a,b=arms['hkb_tile']['records'][0],arms['matched_sham']['records'][0]
        if abs(a['second_norm']-b['second_norm'])>1e-5 or abs(a['second_cosine']-b['second_cosine'])>1e-5:raise RuntimeError('sham mismatch')
        cases.append(dict(key=key,arms=arms,first_wave_exact=True,matched_geometry=True))
    return dict(seed=seed,baseline='b919dcfc3007c3cd91cf86ca89150c800b57f8ef',registered_vocab=len(u.VOCAB),train_ticks=sum(t['ticks'] for t in train),physical_ticks=sum(t['ticks'] for t in train)+sum(a['ticks'] for c in cases for a in c['arms'].values()),cases=cases,qualification='fixed_action_physical_diagnostic_not_adaptive_or_native_language')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--seed',type=int,required=True);a=p.parse_args();print(json.dumps(run(a.root,a.seed),indent=2))
