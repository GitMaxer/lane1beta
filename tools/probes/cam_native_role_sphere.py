"""Actual tiny native same-scene/assignment role probe; detached sphere audit.

One bounded ordinary CE curriculum, repeated native physical visits. Native
and ordered inference are compared at the same exact receiver, not different
training treatments. No detached projector is installed, and no fit label,
partner, old protection basis or solver enters free native generation.
"""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
import json
from pathlib import Path
import random
import resource
import tempfile
import time

import numpy as np
import torch

from tools.probes.cam_native_phase2 import _build
from tools.probes.cam_native_phase8 import _read_row
from tools.probes.cam_source_sphere_joint import fit_source_spheres, score_roles
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase, run_native_generation_probe
from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256
from ziwago.organism.trace_anchor import preflight_trace_anchor, save_trace_anchor
from ziwago.research.cam_context_frontier import _native_distribution
from ziwago.research.cam_context_transport import ContextTransport, context_transport_trial
from ziwago.research.cam_stepwise import _identity

MODES=('native','consistent')
FINAL_CONTROLS=('native_residual1','native_angle1')
CONTROL_POLICIES={
    'native_residual1':ContextTransport('residual',1.),
    'native_angle1':ContextTransport('angle_control',1.),
}
def _route(mode):
    return 'native' if mode in CONTROL_POLICIES else mode
def _policy(mode):
    return CONTROL_POLICIES.get(mode,ContextTransport())
MODULES=['spiking','dendritic','hippocampus']
COLORS=('amber','violet')
FAMILIES=(('lantern','vessel'),('carpet','window'),('pencil','cabinet'),
          ('harbor','bridge'),('garden','wagon'))


@dataclass(frozen=True)
class RoleCase:
    case: GenerationCase
    split: str
    assignment: int
    ask: int
    entities: tuple[str,str]
    target: str


def inventory(train_families=3,fresh_families=2):
    if (type(train_families) is not int or not 1<=train_families<=3
        or type(fresh_families) is not int or not 1<=fresh_families<=2):
        raise ValueError('Bounded role families')
    role=[]
    for i,entities in enumerate(FAMILIES):
        if i>=train_families and (i<3 or i>=3+fresh_families):continue
        fam=f'role-family-{i}';split='train' if i<3 else 'fresh'
        a,b=entities
        for assignment in (0,1):
            values=COLORS if assignment==0 else COLORS[::-1]
            scene=f'the {a} is {values[0]} and the {b} is {values[1]}'
            for ask in (0,1):
                q=f'{scene} which color is the {entities[ask]}'
                target=values[ask]
                case=GenerationCase(f'{fam}-a{assignment}-q{ask}',fam,q,(target,))
                role.append(RoleCase(case,split,assignment,ask,entities,target))
    old=(GenerationCase('old-0','old-train-0','What neurons',('integrate',)),
         GenerationCase('old-1','old-train-1','What basal',('dendrites',)),
         GenerationCase('old-2','old-train-2','What apical',('predictions',)))
    return tuple(role),old


def build(seed):
    c=_build(seed)
    raw=dict(c._id_to_token_raw)
    replacements={8:'amber',9:'violet',10:'the',11:'is',16:'and',17:'which',
                  18:'color',19:'lantern',20:'vessel',21:'carpet',22:'window',
                  23:'pencil',24:'cabinet',25:'harbor',26:'bridge',27:'garden',
                  28:'wagon',29:'of',30:'unknown'}
    for k,v in replacements.items():raw[k]=' '+v
    c._id_to_token_raw=raw
    reverse={v.strip().lower():k for k,v in raw.items()}
    unknown=reverse['unknown']
    c.encode_text=lambda text:[reverse.get(w.strip('.,?!').lower(),unknown) for w in text.split()] or [unknown]
    c.spiking_language_loop.ensure_tokens(sorted(raw))
    return c,unknown


def _validate_inventory(core,role,old,unknown):
    seen=set()
    for c in [r.case for r in role]+list(old):
        p=tuple(core.encode_text(c.prompt));y=tuple(core.encode_text(c.accepted[0]))
        if not p or len(y)!=1 or unknown in p+y or core.eos_token_id in p+y or p in seen:
            raise ValueError('Aliased/unknown predeclared prompt or response')
        seen.add(p)
        if core.decode_tokens(list(y)).strip().lower()!=c.accepted[0].lower():
            raise ValueError('Declared label does not roundtrip native fixture vocabulary')
    families={}
    for r in role:families.setdefault(r.case.family_id,[]).append(r)
    for group in families.values():
        if len(group)!=4 or {r.split for r in group} not in ({'train'},{'fresh'}):
            raise ValueError('One complete 2x2 assignment/query family required')
        for assignment in (0,1):
            left,right=sorted([r for r in group if r.assignment==assignment],key=lambda r:r.ask)
            if (left.case.prompt.split()[:-1]!=right.case.prompt.split()[:-1]
                or left.target==right.target):
                raise ValueError('Same scene must change only asked entity and correct color')
        for ask in (0,1):
            left,right=sorted([r for r in group if r.ask==ask],key=lambda r:r.assignment)
            if (left.case.prompt.split()[-5:]!=right.case.prompt.split()[-5:]
                or sorted(left.case.prompt.split())!=sorted(right.case.prompt.split())
                or left.target==right.target):
                raise ValueError('Assignment swap must preserve query and token bag, change target')
    return sorted(families)


class Budget:
    def __init__(self,max_ticks,max_seconds):
        if (type(max_ticks) is not int or not 1<=max_ticks<=8192
            or type(max_seconds) not in (int,float) or not 0<max_seconds<=300):
            raise ValueError('Bounded native experiment')
        self.max_ticks=max_ticks;self.max_seconds=max_seconds;self.used=0;self.start=time.monotonic()

    def check(self):
        # Linux ru_maxrss in KiB, process peak not native-owner memory.
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>1.5*1024**2:
            raise RuntimeError('Process exceeded 1.5 GiB research RSS guard')
        if self.used>=self.max_ticks or time.monotonic()-self.start>=self.max_seconds:
            raise TimeoutError('No partial CAM role report')

    def charge(self,n):
        if type(n) is not int or n<0:raise ValueError('Invalid native physical tick charge')
        self.used+=n;self.check()

    def remaining(self):
        self.check()
        return dict(max_physical_ticks=self.max_ticks-self.used,
                    max_seconds=self.max_seconds-(time.monotonic()-self.start))


def _capture(core,case,mode,budget,*,old_prefix=False):
    """First position from prompt alone; optional OLD train prefix is explicitly
    teacher-forced solely for the old preservation basis, not free evidence.
    """
    before=_identity(core);clock=int(core.chemistry.tick)
    try:
        with core.evaluation_context(strict_content=True),context_transport_trial(core,_policy(mode)) as trace:
            core.moe_cortex.release_fast_spike_adaptation()
            raw=core.compute_stimulus_vec64(core.encode_text(case.prompt))
            bindings=core.role_filler_binder.extract_slot_bindings(case.prompt)
            q,poles,_=core._prepare_language_query(case.prompt,raw,use_ngrams=False,fast=True,
                role_filler_bindings=bindings,query_preparation_mode=_route(mode))
            q=core._decoder_query(q,poles).detach().clone()
            if len(trace['queries'])!=1:raise RuntimeError('Missing actual prompt preparation trace')
            query=trace['queries'][0];prep=int(core.chemistry.tick)-clock
            budget.charge(prep)
            prefixes=[()] if not old_prefix else [(),tuple(core.encode_text(case.accepted[0]))]
            receipts=[]
            for pos,prefix in enumerate(prefixes):
                r=_native_distribution(core,q,prefix,pos);budget.charge(r['physical_ticks'])
                feature,read_receipt=_read_row(core,r,trace)
                obs=trace['rows'][-1];v=obs['vectors']
                if not torch.equal(v['query'],q.cpu()):raise RuntimeError('Native Mesh query not equal prepared query')
                frame_keys=('source_spike_frames','raw_mesh_frames','fresh_source_mask')
                frame={k:dict(shape=list(v[k].shape),sha256=data_sha256(v[k]),
                              nonzero=int(torch.count_nonzero(v[k]))) for k in frame_keys}
                if (len(obs['physical_tick_ids'])!=r['physical_ticks'] or obs['physical_tick_ids']!=r['physical_tick_ids']
                    or bool(frame['fresh_source_mask']['nonzero'])!=bool(r['eventful'])):
                    raise RuntimeError('Physical frame/decision evidence mismatch')
                logit=v['logits'].numpy()
                receipts.append(dict(position=pos,reference_prefix=old_prefix and pos>0,
                    feature=feature.tolist() if feature is not None else None,actual_full_logits=logit.tolist() if r['eventful'] else None,
                    winner_token_id=obs['winner_token_id'],eventful=r['eventful'],
                    physical_tick_ids=r['physical_tick_ids'],native_dot_exact=read_receipt['native_dot_exact'],
                    native_logits_sha256=r['raw_logits_sha256'],decoder_input_sha256=read_receipt['decoder_input_sha256'],
                    query_sha256=data_sha256(q),actual_mesh_input_sha256=data_sha256(v['token_input']),frames=frame))
            out=dict(case_id=case.case_id,family_id=case.family_id,physical_prefill_ticks=prep,
                actual_query_sha256=data_sha256(q),raw_stimulus_sha256=data_sha256(query['raw']),
                native_pole_sha256=data_sha256(query['native_poles'][0]),
                actual_preparation_sha256=data_sha256(query['actual_prep_input']) if 'actual_prep_input' in query else None,
                pole_count=len(poles),transport_status=query['transport_status'],records=receipts)
        out['capture_usage']=trace['capture_usage']
        return out
    finally:
        if _identity(core)!=before or int(core.chemistry.tick)!=clock:
            raise RuntimeError('Role capture did not restore exact owner')


def _free(core,cases,mode,budget):
    before=_identity(core)
    with context_transport_trial(core,_policy(mode)):
        r=run_native_generation_probe(core,cases,max_tokens=2,release_adaptation=True,detailed_delivery=True,
                                      query_preparation_mode=_route(mode),**budget.remaining())
    budget.charge(r['physical_ticks'])
    if _identity(core)!=before:raise RuntimeError('Role free rollouts failed exact native state restore')
    return {row['case_id']:{k:row[k] for k in ('case_id','family_id','observed_output','surface_ids','decision_ids',
                 'finish_reason','eventless_decisions','completed_correct','physical_ticks')} for row in r['rows']}


def _row_metrics(role,capture,free,core):
    r=capture['records'][0];target=int(core.encode_text(role.target)[0]);other=int(core.encode_text(COLORS[1-COLORS.index(role.target)])[0])
    loop=core.spiking_language_loop;tc=loop.token_to_col[target];oc=loop.token_to_col[other]
    if r['eventful']:
        z=np.asarray(r['actual_full_logits'],dtype=np.float64)
        pair=float(z[tc]-z[oc]);full=float(z[tc]-max(np.delete(z,tc)))
    else:pair=full=None
    return dict(case_id=role.case.case_id,family_id=role.case.family_id,split=role.split,assignment=role.assignment,
        ask=role.ask,entities=list(role.entities),prompt=role.case.prompt,target=role.target,target_id=target,
        capture=capture,pair_margin=pair,full_margin=full,native_conditional_correct=r['winner_token_id']==target if r['eventful'] else None,
        free=free,free_first_token_correct=bool(free['surface_ids'] and free['surface_ids'][0]==target),
        capture_free_first_decision_equal=(r['winner_token_id']==free['decision_ids'][0]
             if r['eventful'] and free['decision_ids'] else None))


def pair_summary(rows):
    groups={}
    for r in rows:groups.setdefault(r['family_id'],[]).append(r)
    result={'same_scene_query':[],'assignment_swap':[]}
    for fam,group in groups.items():
        by={(r['assignment'],r['ask']):r for r in group}
        if len(by)!=4:raise ValueError('Missing 2x2 role capture slots')
        for contrast,keys in (('same_scene_query',[((a,0),(a,1)) for a in range(2)]),
                              ('assignment_swap',[((0,q),(1,q)) for q in range(2)])):
            for left,right in keys:
                a,b=(by[left],by[right]);ra=a['capture']['records'][0];rb=b['capture']['records'][0]
                both=ra['eventful'] and rb['eventful']
                if a['target']==b['target']:raise RuntimeError('Pair targets do not oppose')
                feature_equal=bool(np.array_equal(ra['feature'],rb['feature'])) if both else None
                result[contrast].append(dict(family=fam,split=a['split'],case_ids=[a['case_id'],b['case_id']],
                    both_eventful=both,raw_stimulus_equal=a['capture']['raw_stimulus_sha256']==b['capture']['raw_stimulus_sha256'],
                    native_pole_equal=a['capture']['native_pole_sha256']==b['capture']['native_pole_sha256'],
                    actual_preparation_equal=a['capture']['actual_preparation_sha256']==b['capture']['actual_preparation_sha256'],
                    actual_query_equal=a['capture']['actual_query_sha256']==b['capture']['actual_query_sha256'],
                    actual_mesh_input_equal=ra['actual_mesh_input_sha256']==rb['actual_mesh_input_sha256'],
                    native_decoder_feature_equal=feature_equal,
                    signed_pair_margins=[a['pair_margin'],b['pair_margin']],
                    full_margins=[a['full_margin'],b['full_margin']],
                    both_conditional_correct=bool(a['native_conditional_correct'] and b['native_conditional_correct']) if both else None,
                    both_pairwise_positive=min(a['pair_margin'],b['pair_margin'])>0 if both else None,
                    both_free_first_correct=bool(a['free_first_token_correct'] and b['free_first_token_correct']),
                    both_free_exact_eos=bool(a['free']['completed_correct'] and b['free']['completed_correct'])))
    summary={}
    for contrast,rs in result.items():
        summary[contrast]={}
        for split in ('train','fresh'):
            z=[r for r in rs if r['split']==split]
            summary[contrast][split]=dict(pairs=len(z),both_eventful=sum(r['both_eventful'] for r in z),
                exact_raw_alias=sum(r['raw_stimulus_equal'] for r in z),
                exact_native_pole_alias=sum(r['native_pole_equal'] for r in z),
                exact_preparation_alias=sum(r['actual_preparation_equal'] for r in z),
                exact_query_alias=sum(r['actual_query_equal'] for r in z),
                exact_mesh_input_alias=sum(r['actual_mesh_input_equal'] for r in z),
                exact_eventful_feature_alias=sum(r['native_decoder_feature_equal'] is True for r in z),
                both_conditional_correct=sum(r['both_conditional_correct'] is True for r in z),
                both_pairwise_positive=sum(r['both_pairwise_positive'] is True for r in z),
                both_free_first_correct=sum(r['both_free_first_correct'] for r in z),
                both_free_exact_eos=sum(r['both_free_exact_eos'] for r in z))
    return dict(summary=summary,pairs=result)


def evaluate(core,role,old,budget,*,modes=MODES,fixed_old=None):
    anchor=_identity(core);source=runtime_source_sha256();clock=int(core.chemistry.tick)
    loop=core.spiking_language_loop;W=loop.w_projector.detach().cpu().numpy().copy()
    columns=tuple(int(loop.token_to_col[int(core.encode_text(c)[0])]) for c in COLORS)
    receipts={}
    with tempfile.TemporaryDirectory(prefix='cam-role-sphere-anchor-') as d:
        path=Path(d)/'fixture.pt';receipt=save_trace_anchor(core,path)
        if preflight_trace_anchor(core,path,receipt).get('status')!='EXACT_ANCHOR_VERIFIED':
            raise RuntimeError('Unverified disposable role receiver')
    try:
        # Keep a common prospective OLD TRAIN protection span for all modes
        # and visits. Its coordinates are captured at the baseline consistent
        # route before role training, not reconstructed post-treatment.
        for mode in modes:
            old_capture=[_capture(core,c,mode,budget,old_prefix=True) for c in old]
            role_capture={r.case.case_id:_capture(core,r.case,mode,budget) for r in role}
            free=_free(core,[r.case for r in role]+list(old),mode,budget)
            rows=[_row_metrics(r,role_capture[r.case.case_id],free[r.case.case_id],core) for r in role]
            pair=pair_summary(rows)
            xold=[r['feature'] for c in old_capture for r in c['records'] if r['eventful']]
            receipts[mode]=dict(pair,rows=rows,old_capture=old_capture,
                old_free=[free[c.case_id] for c in old],old_current_eventful_rows=len(xold),
                old_protection_declared_rows=2*len(old),transport_policy=_policy(mode).__dict__.copy())
        if fixed_old is None:
            base=receipts['consistent']
            old_rows=[r['feature'] for c in base['old_capture'] for r in c['records'] if r['eventful']]
            fixed_old=dict(rows=old_rows,anchor_sha256=anchor,mode='consistent',
                           observed_rows=len(old_rows),declared_rows=2*len(old),
                           rows_sha256=data_sha256(old_rows))
        if data_sha256(fixed_old['rows'])!=fixed_old['rows_sha256']:
            raise RuntimeError('Prospective old train span changed')
        for mode,m in receipts.items():
            train=[r for r in m['rows'] if r['split']=='train'];fresh=[r for r in m['rows'] if r['split']=='fresh']
            ta=[r for r in train if r['capture']['records'][0]['eventful']]
            fa=[r for r in fresh if r['capture']['records'][0]['eventful']]
            def xy(rs):
                return np.asarray([r['capture']['records'][0]['feature'] for r in rs]), np.asarray([1 if r['target']==COLORS[0] else -1 for r in rs],dtype=int)
            detached={}
            if len(ta)!=len(train):
                detached['status']='ABSTAIN_INCOMPLETE_TRAIN_ROLE_COVERAGE'
            else:
                x,y=xy(ta)
                for name,old_rows in (('unprotected',[]),('fixed_old_train_observed_span',fixed_old['rows'])):
                    if name!='unprotected' and not old_rows:
                        detached[name]={'status':'ABSTAIN_NO_EVENTFUL_OLD_PROTECTION_ROWS'}
                        continue
                    fit,candidate=fit_source_spheres(x,y,W,columns,old_rows,margin=.05,radius=2.)
                    # Heldout enters no fit or candidate selection. Detached
                    # heldout scan only when all train signed margins verified.
                    if fa:
                        h,t=xy(fa)
                        fit['fresh_baseline_scan']=score_roles(h,t,W,columns,.05)
                        if candidate is not None:fit['fresh_detached_scan']=score_roles(h,t,candidate,columns,.05)
                    fit['fresh_declared_rows']=len(fresh);fit['fresh_eventful_rows']=len(fa)
                    detached[name]=fit
            m.update(train_declared_rows=len(train),train_eventful_rows=len(ta),
                     fresh_declared_rows=len(fresh),fresh_eventful_rows=len(fa),detached_joint=detached)
    finally:
        if (_identity(core)!=anchor or int(core.chemistry.tick)!=clock or runtime_source_sha256()!=source
            or not np.array_equal(loop.w_projector.detach().cpu().numpy(),W)):
            raise RuntimeError('Role study mutated source receiver or projector')
    return dict(anchor_sha256=anchor,source_sha256=source,clock=clock,anchor_restored=True,
                measured_color_norms=np.linalg.norm(W[:,columns].astype(float),axis=0).tolist(),
                registered_vocab=len(loop.token_ids),role_columns=list(columns),fixed_old_train_span=fixed_old,modes=receipts)


def tool_source_receipt():
    folder=Path(__file__).resolve().parent
    names=('cam_native_role_sphere.py','cam_source_sphere_joint.py','cam_native_phase2.py',
           'cam_native_phase8.py','sll_minimal_intervention.py')
    files={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in names}
    return dict(tool_files_sha256=files,tool_source_sha256=data_sha256(files))


def run(seed=17,*,visits=2,train_families=3,fresh_families=2,max_ticks=8192,max_seconds=180.,final_controls=True):
    if type(seed) is not int or not 0<=seed<=2**32-1 or type(visits) is not int or not 1<=visits<=2 or type(final_controls) is not bool:
        raise ValueError('Bounded native role fixture')
    rng=random.getstate();npr=np.random.get_state();tr=torch.random.get_rng_state();threads=torch.get_num_threads()
    budget=Budget(max_ticks,max_seconds)
    try:
        core,unknown=build(seed);role,old=inventory(train_families,fresh_families)
        _validate_inventory(core,role,old,unknown);source=runtime_source_sha256()
        initial=core.export_runtime_state();pinned=data_sha256(initial);clock=int(core.chemistry.tick)
        def learn(cases,wave,mode):
            pairs=[TokenizedDialogPair('cam-role-sphere-train-only',core.encode_text(c.prompt),
                      core.encode_text(c.accepted[0]),2.5,split='train') for c in cases]
            start=int(core.chemistry.tick)
            r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=MODULES,
                                                        query_preparation_mode=mode,mesh_recovery_extra_windows=1)
            n=int(core.chemistry.tick)-start;budget.charge(n)
            return dict(wave=wave,mode=mode,physical_ticks=n,targets=2*len(cases),
                native_updates=r['spiking_token_updates'],native_eventless=r['spiking_eventless_tokens'],
                train_case_ids=[c.case_id for c in cases])
        try:
            old_training=learn(old,1,'native')
            stages=[dict(stage='before_role_training',evaluation=evaluate(core,role,old,budget))]
            fixed_old=stages[0]['evaluation']['fixed_old_train_span']
            train=[r.case for r in role if r.split=='train']
            for i in range(visits):
                # Ordinary native CE, not the new detached solver. Reverse
                # order on the second physical visit; no holdout feedback.
                training=learn(train if i==0 else list(reversed(train)),i+2,'consistent')
                modes=MODES+FINAL_CONTROLS if final_controls and i==visits-1 else MODES
                stages.append(dict(stage=f'role_visit_{i+1}',training=training,
                                   evaluation=evaluate(core,role,old,budget,modes=modes,fixed_old=fixed_old)))
            # The positive old TRAIN baseline may be sparse/zero. Explicit
            # same-mode per-case preservation only, no old-unseen retention.
            for stage in stages[1:]:
                baseline=stages[0]['evaluation']['modes']
                for mode,m in stage['evaluation']['modes'].items():
                    if mode not in baseline:
                        m['old_train_free_retention']={'status':'NO_MATCHED_PRE_ROLE_MODE_BASELINE'}
                        continue
                    earlier={r['case_id']:r['completed_correct'] for r in baseline[mode]['old_free']}
                    later={r['case_id']:r['completed_correct'] for r in m['old_free']}
                    m['old_train_free_retention']=dict(old_positive_baseline=sum(earlier.values()),
                        retained=sum(earlier[k] and later[k] for k in earlier),
                        lost=sum(earlier[k] and not later[k] for k in earlier),
                        gained=sum(not earlier[k] and later[k] for k in earlier),
                        old_model_unseen_measured=False)
        finally:
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if (_identity(core)!=pinned or int(core.chemistry.tick)!=clock
                or runtime_source_sha256()!=source):raise RuntimeError('Role experiment initial owner restore failed')
        return dict(status='TINY_NATIVE_ROLE_DIAGNOSTIC_NOT_ACCEPTED',seed=seed,source_sha256=source,
                    fixture_tokenizer='synthetic fixed vocabulary/stand-in token representations',
                    fixture_vocabulary_sha256=data_sha256(sorted(core._id_to_token_raw.items())),
                    **tool_source_receipt(),
                    initial_restored=True,training_policy='ordinary CE using consistent ordered native preparation',
                    training_comparison='sequential physical visits; not matched treatment arms',
                    final_control_protocol='fixed native tangent residual and equal-angle control at gain 1; same final exact source; no fit or selection' if final_controls else 'disabled',
                    old_training=old_training,stages=stages,physical_ticks=budget.used,
                    peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                    seconds=time.monotonic()-budget.start,detached_candidate_installed=False,
                    holdout_used_for_fit=False,G3_tested=False,release_permitted=False)
    finally:
        random.setstate(rng);np.random.set_state(npr);torch.random.set_rng_state(tr);torch.set_num_threads(threads)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=17);p.add_argument('--visits',type=int,default=2)
    p.add_argument('--train-families',type=int,default=3);p.add_argument('--fresh-families',type=int,default=2)
    p.add_argument('--max-ticks',type=int,default=8192);p.add_argument('--max-seconds',type=float,default=180.)
    p.add_argument('--no-final-controls',action='store_true');p.add_argument('--out',required=True,type=Path)
    a=p.parse_args(argv)
    if a.out.exists() or a.out.is_symlink():p.error('Refuse existing output')
    r=run(a.seed,visits=a.visits,train_families=a.train_families,fresh_families=a.fresh_families,
          max_ticks=a.max_ticks,max_seconds=a.max_seconds,final_controls=not a.no_final_controls)
    with a.out.open('x') as f:json.dump(r,f,allow_nan=False)
    print(r['status'],r['physical_ticks'],r['peak_process_rss_mib'])
    return 0


if __name__=='__main__':raise SystemExit(main())
