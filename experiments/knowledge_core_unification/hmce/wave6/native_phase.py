#!/usr/bin/env python3
"""Wave 6 native mixed-length, event-qualified and yoked exposure experiment."""
from __future__ import annotations
import argparse,contextlib,itertools,json,sys
from pathlib import Path
from hashlib import sha256
import torch
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/x) for x in ('wave5','wave4','wave3','wave2')]
import native_sequence as w5
import native_dendritic as w3
import native_credit as w4
from evidence import digest
from ziwago.core.dendritic_binding import BranchBinding,BranchProfile
from ziwago.core.sequence_attractor import SequenceFrame,NativeEligibility,role_index
from ziwago.core.spatiotemporal_credit import LocalCredit
from ziwago.core.phase_recovery import CompositionalFrame,prefix_cue,EventQualifiedRecovery,PhysiologyBinding
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256

MODES=('compose','recover','frame','yoked','D7_off')
COMPOSED=('compose','yoked','D7_off')
ADAPTIVE=('compose','recover','D7_off')
PROTOS={};YOKE=[];YOKE_INDEX=0;MODE=None;DIAG=None

def inputs(core):
    model,packets,receipts,cases=w5.inputs(core)
    for c in cases:
        if c['family']=='A' and c['y']==-1:
            c['answer']='the routine is quite fine';c['targets']=core.encode_text(c['answer'])
    assert {len(c['targets']) for c in cases}=={3,4,5},[(c['id'],c['targets']) for c in cases]
    shared=set.intersection(*(set(c['targets']) for c in cases if c['split']=='train'))
    assert shared and core.eos_token_id not in set().union(*(set(c['targets']) for c in cases))
    return model,packets,receipts,cases

@contextlib.contextmanager
def route_context(core,model,packets,receipts,adapter,mode,records,*,grant=True):
    global MODE,YOKE_INDEX
    old_mode=MODE;MODE=mode
    names=('_prepare_language_query','_language_token_components')
    originals={n:getattr(core,n) for n in names};prior={n:(n in vars(core),vars(core).get(n)) for n in names}
    loop=core.spiking_language_loop;old_learn=loop.learn;learn_prior=('learn' in vars(loop),vars(loop).get('learn'))
    owners=tuple(c.dendrite for c in core.moe_cortex.columns)
    active=None;sessions=[];pending=None;query_trace={};query=None;memory=None;used=[];plan=None
    def prepare(prompt,*args,**kwargs):
        nonlocal active,query_trace,pending,query,memory
        txt=prompt.strip();bound=adapter['profiles'].get(txt);src=adapter['compiler'].sources.get(txt)
        valid=(bound is not None and src is not None and src.packet_pin==packets[txt].pin and bound[0].source_pin==src.pin and bound[0].model_pin==digest([model.pin,adapter['compiler'].atlas.pin]))
        if valid:profile,receipt=bound
        else:profile=BranchProfile('0'*64,'0'*64,(0.,)*7,(False,)*7);receipt={'status':'unbound_or_stale'}
        query=(args[0] if args else kwargs['q_raw']).detach().float().reshape(-1).clone()
        if query.shape!=(64,) or not bool(torch.isfinite(query).all()):raise ValueError('native query vector')
        if DIAG is not None and DIAG[0]=='physiology':
            _,contrast,adaptive,soma,release=DIAG
            active=PhysiologyBinding(owners,profile,mode='typed',grant=grant,max_mv=6.,contrast_mode=contrast,adaptive=adaptive,soma_mode=soma)
        else:active=BranchBinding(owners,profile,mode='stock' if mode=='stock' else 'typed',grant=grant,max_mv=6.)
        memory=NativeEligibility(loop,owners,profile) if grant and mode!='stock' else None
        recalled=memory.recall(active,query,allow=mode!='D7_off') if memory is not None else 'withheld'
        row=dict(prompt=txt,mode=mode,retained_context=recalled,role=role_index(profile),diagnostic=DIAG,credit=[],forward=[])
        sessions.append((txt,active,receipt,row))
        with active.activate():result=originals[names[0]](prompt,*args,**kwargs)
        query_trace={i:active.trace[i] for i in {r['owner'] for r in active.receipts}};pending=None
        return result
    def token(*args,**kwargs):
        nonlocal pending,plan
        if active is None:return originals[names[1]](*args,**kwargs)
        pos=int(args[2] if len(args)>2 else kwargs['pos']);prefix=args[1] if len(args)>1 else kwargs['prefix']
        if len(prefix)!=pos:raise ValueError('observed prefix position mismatch')
        enabled=grant and mode!='stock'
        frame=(CompositionalFrame(loop,active.profile,pos,enabled,prefix_cue(core.get_vec64(t) for t in prefix))
               if enabled and mode in COMPOSED else SequenceFrame(loop,active.profile,pos,enabled))
        learning=bool(kwargs.get('cortical_learning',False));policy=None;requested=0
        if learning and enabled and mode in ADAPTIVE:
            requested=1;policy=EventQualifiedRecovery(core,mode='adaptive',cap=requested)
        elif learning and enabled and mode=='yoked':
            if plan is None:
                # Exact same family-level aggregate exposure, blind circular
                # shift by three teaching positions, no event-conditioned release.
                q=YOKE[YOKE_INDEX];plan=q[3:]+q[:3]
            if len(used)>=len(plan):raise ValueError('yoked schedule overrun')
            requested=plan[len(used)]
            if requested:policy=EventQualifiedRecovery(core,mode='yoked',cap=requested)
        if policy is not None:kwargs['mesh_recovery_extra_windows']=requested
        start=len(active.receipts)
        with active.activate(),frame.activate(),(policy.activate() if policy else contextlib.nullcontext()):result=originals[names[1]](*args,**kwargs)
        components,out,l5,ids=result;scores=components.get('mesh_decoder',components.get('spiking'))
        read=frame.transform(loop.last_features).detach().clone() if learning and enabled else None
        pending=(out,pos,frame,read)
        if learning and enabled:
            d=getattr(out,'dwell_telemetry',{}) or {};extra=int(d.get('recovery_extra_windows_used',0));used.append(extra)
            if mode=='yoked' and extra!=requested:raise RuntimeError('yoked exposure not physically admitted')
            frames=tuple(out.zone_event_frames)
            row=dict(position=pos,requested=requested,extra=extra,actual_ticks=len(frames),winners=int(loop.last_mesh_winner_count),
              frame_pin=list(frame.pin),recovery=[] if policy is None else policy.audit)
            sessions[-1][3]['forward'].append(row)
        elif DIAG is not None:
            s=w4.signature(active,start,out,loop,scores,pos,learning);s['frame_pin']=list(frame.pin);s['read_features']=w4.vector(frame.transform(loop.last_features));sessions[-1][3]['forward'].append(s)
        return result
    def learn(out,target,*args,**kwargs):
        if active is None or pending is None or pending[0] is not out or mode=='stock' or not grant:return old_learn(out,target,*args,**kwargs)
        pos,frame,read=pending[1:];closure=int(target)==core.eos_token_id;audit=[]
        policy=LocalCredit(loop,owners,mode='causal',grant=True,profile=active.profile,position=pos,closure=closure,prototypes=PROTOS.setdefault(mode,{}),report=audit)
        old=[(t.w_syn.clone(),t.w_apical_gate.clone()) for t in owners]
        with frame.activate(),policy.activate():result=old_learn(out,target,*args,**kwargs)
        retained=False
        if result.get('updated') and read is not None:
            retained=memory.commit(frame=frame,phase=policy.phase,read=read,query=query,trace=query_trace)
        sessions[-1][3]['credit'].append(dict(position=pos,phase='closure' if closure else 'onset' if pos==0 else 'content',updated=bool(result.get('updated')),skip=result.get('skip_reason'),receivers=audit,retained=retained,applied_basal=[float((t.w_syn-w).norm()) for t,(w,g) in zip(owners,old)],applied_apical=[float((t.w_apical_gate-g).norm()) for t,(w,g) in zip(owners,old)],native_mesh_norm=float(result.get('mesh_update_norm',0)),native_readout_norm=float(result.get('readout_applied_delta_norm',0))))
        return result
    setattr(core,names[0],prepare);setattr(core,names[1],token);setattr(loop,'learn',learn)
    try:yield
    finally:
        if learn_prior[0]:setattr(loop,'learn',learn_prior[1])
        else:delattr(loop,'learn')
        for name,(had,p) in prior.items():
            if had:setattr(core,name,p)
            else:delattr(core,name)
        for txt,b,r,row in sessions:
            if isinstance(b,PhysiologyBinding):row.update(ignition=b.ignition_audit,somatic=b.somatic_audit,threshold=b.threshold_audit,contrast=b.contrast_audit)
            records.append(dict(**w3.reduce_branch(b,txt,r),wave6=row))
        if used and mode=='compose':YOKE.append(used.copy())
        if used and mode=='yoked':
            if used!=plan:raise RuntimeError('incomplete yoked schedule')
            YOKE_INDEX+=1
        MODE=old_mode

NATIVE_PROBE=w3.run_native_generation_probe
def probe(core,inv,**kwargs):
    global DIAG
    kwargs['max_tokens']=7
    out=NATIVE_PROBE(core,inv,**kwargs)
    if len(inv)!=10 or MODE!='compose':return out
    snapshot=core.export_runtime_state();expected=w3.state_digest(core);audits=[];perturbed=[]
    panel=[c for c in inv if c.case_id in ('B-train-1','B-train--1')]
    # Full matched 2x2x2: ignition threshold, native vs linear soma, ALIF release.
    for adaptive,soma,release in itertools.product((False,True),('native','linear_clamp'),(False,True)):
        for case in panel:
            DIAG=('physiology','off',adaptive,soma,release)
            try:
                with core.evaluation_context():
                    if release:core.moe_cortex.release_fast_spike_adaptation()
                    q=core.compute_stimulus_vec64(core.encode_text(case.prompt));q,poles,_=core._prepare_language_query(case.prompt,q,use_ngrams=core.use_ngrams,fast=True,hippocampal_learning_override=False);q=core._decoder_query(q,poles)
                    _,o,_,_=core._language_token_components(q,[],0,cortical_learning=False,hippocampal_learning=False,include_auxiliary_heads=False,mesh_recovery_extra_windows=1)
                    audits.append(dict(case=case.case_id,adaptive=adaptive,soma=soma,release=release,ticks=[f.tick_id for f in o.zone_event_frames],winners=core.spiking_language_loop.last_mesh_winner_count))
            finally:DIAG=None;w3.restore(core,snapshot,expected)
    # Forced observed-prefix challenge, not a free-acquisition success. Drive
    # actual prefix steps and independently roll out all remaining native scores.
    case=next(c for c in inv if c.case_id=='B-train--1')
    for text in ('the receiver','the sender','the recipient'):
        DIAG=('observed_prefix',text)
        try:
            with core.evaluation_context():
                core.moe_cortex.release_fast_spike_adaptation();q=core.compute_stimulus_vec64(core.encode_text(case.prompt));q,poles,_=core._prepare_language_query(case.prompt,q,use_ngrams=core.use_ngrams,fast=True,hippocampal_learning_override=False);q=core._decoder_query(q,poles)
                forced=core.encode_text(text);prefix=[];decisions=[];winners=[]
                for pos in range(7):
                    comp,o,_,ids=core._language_token_components(q,prefix,pos,cortical_learning=False,hippocampal_learning=False,include_auxiliary_heads=False,mesh_recovery_extra_windows=1)
                    selected=int(ids[int(comp['mesh_decoder'].argmax())]);decisions.append(selected);winners.append(int(core.spiking_language_loop.last_mesh_winner_count))
                    actual=forced[pos] if pos<len(forced) else selected
                    if actual==core.eos_token_id:break
                    prefix.append(actual)
                perturbed.append(dict(forced=forced,actual_prefix_and_continuation=prefix,raw_argmax=decisions,winners=winners,output=core.decode_tokens(prefix).strip(),native_eos=bool(decisions[-1]==core.eos_token_id and len(decisions)>len(forced))))
        finally:DIAG=None;w3.restore(core,snapshot,expected)
    out['wave6_frozen_physiology']=audits;out['wave6_prefix_challenge']=perturbed
    return out

ORIG_EMIT=w3.emit;ORIG_SUMMARY=w3.summary
def summary(t):
    return dict(**ORIG_SUMMARY(t),**{k:t.get(k,0) for k in ('spiking_recovery_extra_windows','spiking_recovered_tokens')})
def emit(fp,row):
    if row['stage']=='arm_restored':PROTOS.pop(row.get('mode'),None)
    if row['stage']=='start':row['wave6_runner_sha256']=sha256(Path(__file__).read_bytes()).hexdigest()
    ORIG_EMIT(fp,row)
    if row['stage'] in ('start','before_A','train_A','after_A','train_B','after_B','arm_restored','complete'):
        print(row['seed'],row.get('mode',''),row['stage'],flush=True)

RUNTIME=('4d6f89cc46bb9b999387c2f25e51506580d9ca5452d83432f8de2435855dcf35', 237)
def main():
    global YOKE_INDEX
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[8311,8317]);p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES));a=p.parse_args()
    if 'yoked' in a.modes and ('compose' not in a.modes or a.modes.index('compose')>a.modes.index('yoked')):raise ValueError('compose must precede yoked')
    w3.CASES=tuple((*x[:-1],w5.REPL[x[-1]]) for x in w3.CASES)
    w3.make_inputs=inputs;w3.route_context=route_context;w3.emit=emit;w3.summary=summary;w3.run_native_generation_probe=probe;w3.RUNTIME=RUNTIME
    with a.out.open('x',encoding='utf-8') as f:
        for seed in a.seeds:
            PROTOS.clear();YOKE.clear();YOKE_INDEX=0
            w3.run(seed,'cpu',w3.ROOT,f,a.modes,1,1100.)
if __name__=='__main__':main()
