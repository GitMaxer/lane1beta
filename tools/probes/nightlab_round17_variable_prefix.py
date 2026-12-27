"""Independent variable-length actual-native diagnostic, no runtime changes.

Matched short/long queries share a canonical first content token. True EOS
and continuation are both possible at logical position one, unlike R13.
Training, if any, is external diagnostic linear fit; no weight installation.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from contextlib import contextmanager
from unittest.mock import patch
import argparse
import json
import numpy as np
import torch

from tools.probes.nightlab_round05_native_response import fixture
from tools.probes.nightlab_round13_teacher_alignment import fit_ridge
from tools.probes.nightlab_round15_speech_margin import normalized_candidate,CAP
from tools.probes.role_family_margin_hull import role_family_margin_hull
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.trace_capture import capture_native_observations

VOCAB=32;EOS=31
ENTITIES=('alpha','beta','gamma','delta');HUES=('red','blue','green','gold')
ROLES=('agent','recipient');LENGTHS=('short','long')
WORDS={w:i+1 for i,w in enumerate(ENTITIES)}|{w:i+5 for i,w in enumerate(HUES)}|{
    'gives':9,'shows':10,'query':11,'agent':12,'recipient':13,'short':14,'long':15,'.':16}
WORDS.update({f'scene{i}':20+i for i in range(8)})
WORDS.update({f'tok{i}':i for i in range(EOS) if i not in WORDS.values()})
PAIRS=(('alpha','beta'),('beta','alpha'),('gamma','delta'),('delta','gamma'),
       ('alpha','gamma'),('gamma','alpha'),('beta','delta'),('delta','beta'))
SPLIT=('train',)*4+('dev',)*4

@dataclass(frozen=True)
class Case:
    family:str
    split:str
    prompt:str
    role:str
    length:str
    response:str

def cases():
    rows=[]
    for i,(a,b) in enumerate(PAIRS):
        # Scene-dependent hue, not constant token-to-hue memorization.
        shift=0 if SPLIT[i]=='train' else 1
        ha=HUES[(i+shift)%4]
        hb=HUES[(i+shift+2)%4]
        for role in ROLES:
            name,hue=(a,ha) if role=='agent' else (b,hb)
            for length in LENGTHS:
                prompt=f'scene{i} {a} {ha} {"gives" if i%2==0 else "shows"} {b} {hb} query {role} {length}'
                rows.append(Case(f'scene{i}',SPLIT[i],prompt,role,length,
                                 name if length=='short' else f'{name} {hue}'))
    return tuple(rows)


def role_code(prompt):
    tokens=prompt.split()
    if len(tokens)!=9 or tokens[-3]!='query' or tokens[-2] not in ROLES or tokens[-1] not in LENGTHS:
        raise ValueError('unsupported explicit query grammar')
    x=torch.zeros(8,256)
    base=0 if tokens[-2]=='agent' else 128
    for m in range(8):x[m,base+5*m:base+5*m+5]=1
    return x


def make_owner(seed=37):
    core=fixture(seed,capacitance=.1,ff_strength=1.8,dwell=4)
    core.encode_text=lambda text:[WORDS[w] for w in text.lower().split()]
    core._id_to_token_raw={v:(' '+k) for k,v in WORDS.items()}
    core._id_to_token_raw[EOS]='<|endoftext|>'
    for i in range(VOCAB):core.dendritic_plateau_readout._ensure_token_col(i)
    return core


@contextmanager
def observe(core,prompt,aligned):
    native=type(core)._language_token_distribution;rows=[]
    code=role_code(prompt) if aligned else None;loop=core.spiking_language_loop
    def wrapper(self,q,prefix,pos,*args,**kw):
        assert self is core and loop._active_role_aligned_trace is None
        loop._active_role_aligned_trace=code if pos==0 else None
        try:
            tokens,logits,out,l5=native(self,q,prefix,pos,*args,**kw)
            feature=loop.last_features.detach().cpu().clone()
            read=loop.decoder_input(feature).detach().cpu().clone()
            event=bool(loop.last_spike_nonzero)
            if event:assert torch.equal(read@loop.w_projector,logits)
            rows.append({'position':pos,'prefix':tuple(prefix),'tokens':tuple(tokens),
                         'eventful':event,'feature':feature,'read':read,'logits':logits.detach().cpu().clone(),
                         'physical_sha':data_sha256([(f.tick_id,f.active_zone_ids,f.mesh_final_source,
                             f.mesh_activity,f.zone_afferents,f.spikes_by_zone) for f in out.zone_event_frames]),
                         'tick_ids':tuple(f.tick_id for f in out.zone_event_frames)})
            return tokens,logits,out,l5
        finally:loop._active_role_aligned_trace=None
    with patch.object(type(core),'_language_token_distribution',wrapper):yield rows


def capture(core,c,aligned,*,free=False):
    anchor=data_sha256(core.export_runtime_state());loop=core.spiking_language_loop
    if free:
        with core.evaluation_context():
            with observe(core,c.prompt,aligned) as rows,capture_native_observations(loop,verify_destination_support=True) as cap:
                result=core.pure_neural_generate_response(c.prompt,max_tokens=3,release_adaptation=False)
        outcome={'decision_ids':result['selected_decoder_decision_token_ids'],
                 'surface_ids':result['selected_surface_token_ids'],'finish':result['generation_finish_reason']}
    else:
        with observe(core,c.prompt,aligned) as rows,capture_native_observations(loop,verify_destination_support=True) as cap:
            result=core.teacher_forced_likelihood(c.prompt,c.response,native_trace_diagnostics=True)
        assert result['available'] and result['termination']['available']
        outcome={'predicted_token_ids':result['predicted_token_ids'],'termination':result['termination'],
                 'physical_ticks':result['measured_physical_ticks']}
    if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError('raw native rollback mismatch')
    assert len(rows)==len(cap.observations)
    for r,o in zip(rows,cap.observations):
        assert r['tick_ids']==o.tick_ids and r['eventful']==o.eventful
        assert torch.equal(r['feature'],o.post_role)
        assert (o.role_trace is not None)==(aligned and r['position']==0)
        assert r['tokens']==tuple(range(VOCAB))
        r['observation_sha']=data_sha256(vars(o));r['pre_role']=o.pre_role
    return rows,outcome,anchor


def score_summary(scores,y,pos,event):
    reports={}
    for name,subset in [('content',y!=EOS),('true_eos',y==EOS),
                       ('position1_continue',(pos==1)&(y!=EOS)),
                       ('position1_stop',(pos==1)&(y==EOS))]:
        mask=subset&event;s=scores[mask];t=y[mask]
        if not len(t):
            reports[name]={'total':int(subset.sum()),'eventful':0,'top1':0,'rank_mean':None,'minimum_margin':None}
            continue
        selected=s.gather(1,t[:,None]).flatten()
        rank=1+(s>selected[:,None]).sum(1)+((s==selected[:,None])&(torch.arange(VOCAB)<t[:,None])).sum(1)
        other=s.clone();other.scatter_(1,t[:,None],float('-inf'))
        margin=selected-other.max(1).values
        reports[name]={'total':int(subset.sum()),'eventful':len(t),'top1':int((rank==1).sum()),
            'rank_mean':float(rank.double().mean()),'minimum_margin':float(margin.min()),
            'mean_margin':float(margin.mean()),'margin_ge_point1':int((margin>=.1).sum()),
            'eos_selected':int((s.argmax(1)==EOS).sum())}
    return reports


def compare_same_prefix(short,long):
    """True EOS vs one continuation label at the identical canonical prefix.

    If common margin m>0 is required at both reads, subtraction gives
       2m <= (x_short - x_long)ᵀ(w_EOS - w_color)
           <= 2c||x_short - x_long||.
    Necessary upper bound only; all registered competitors still apply.
    """
    assert short['target']==EOS and long['target']!=EOS
    assert short['position']==long['position']==1
    assert short['row']['prefix']==long['row']['prefix']
    a,b=short['row'],long['row']
    if not a['eventful'] or not b['eventful']:
        return {'eventful_both':False,'ceiling':None}
    delta=a['read'].double()-b['read'].double()
    return {'eventful_both':True,'prefix':list(a['prefix']),'continuation_target':long['target'],
            'physical_equal':a['physical_sha']==b['physical_sha'],
            'feature_l2':float((a['feature']-b['feature']).norm()),
            'read_l2':float(delta.norm()),'logit_l2':float((a['logits']-b['logits']).norm()),
            'ceiling':CAP*float(delta.norm()),'short_read_sha':data_sha256(a['read']),
            'long_read_sha':data_sha256(b['read'])}


def fit_eval(data,base):
    train=[r for r in data if r['split']=='train'];dev=[r for r in data if r['split']=='dev']
    assert {r['family'] for r in train}.isdisjoint({r['family'] for r in dev})
    def tensors(rs):
        return (torch.stack([r['row']['read'] for r in rs]),
                torch.tensor([r['target'] for r in rs]),torch.tensor([r['position'] for r in rs]),
                torch.tensor([r['row']['eventful'] for r in rs]))
    tx,ty,tp,te=tensors(train);dx,dy,dp,de=tensors(dev)
    candidate,touched=normalized_candidate(base,tx[te],ty[te],include_eos=True)
    # Controls intentionally use declared query length only in the second
    # arm. Position alone cannot separate pos1 stopping/continuing.
    def controls(rs,query_length):
        return torch.tensor([[int(r['position']==p) for p in range(3)]+
            [int(r['role']=='agent'),int(r['role']=='recipient')]+
            ([int(r['length']=='short' and r['position']==1),
              int(r['length']=='long' and r['position']==1)] if query_length else [])
            for r in rs],dtype=torch.double)
    ctrl={}
    for name,mode in [('position_and_role_only',False),('position_role_and_query_length',True)]:
        a,b=controls(train,mode),controls(dev,mode);ww=fit_ridge(a[te],ty[te])
        ctrl[name]={'train':score_summary(a@ww,ty,tp,te),'dev':score_summary(b@ww,dy,dp,de)}
    # Binary target-independent EOS-vs-continuation probe isolates the
    # positional shortcut despite 4 hue classes splitting probability mass.
    def stop_control(rs,query_length):
        return torch.tensor([[int(r['position']==p) for p in range(3)]+
           ([int(r['length']=='short'),int(r['length']=='long'),
              int(r['length']=='short' and r['position']==1)] if query_length else [])
           for r in rs],dtype=torch.double)
    binary={}
    for name,mode in [('position_only',False),('position_plus_query_length',True)]:
        a,b=stop_control(train,mode),stop_control(dev,mode)
        target=(ty==EOS).double()
        wt=a[te].T@torch.linalg.solve(a[te]@a[te].T+.01*torch.eye(int(te.sum()),dtype=torch.double),target[te])
        pred=b@wt>=.5;mask=(dp==1)&de
        binary[name]={'pos1_correct':int((pred[mask]==(dy[mask]==EOS)).sum()),'pos1_total':int(mask.sum()),
                      'pos1_stop_predicted':int(pred[mask].sum()),'actual_stop':int((dy[mask]==EOS).sum())}
    return {'train_rank':int(torch.linalg.matrix_rank(tx[te].double())),
            'dev_rank':int(torch.linalg.matrix_rank(dx[de].double())),
            'train_native':score_summary(tx@base,ty,tp,te),'dev_native':score_summary(dx@base,dy,dp,de),
            'train_normalized':score_summary(tx@candidate,ty,tp,te),'dev_normalized':score_summary(dx@candidate,dy,dp,de),
            'touched':touched,'untouched':VOCAB-len(touched),'candidate_sha':data_sha256(candidate),
            'delta_norm':float((candidate-base).double().norm()),'controls':ctrl,'binary_stop_controls':binary}


def position1_hull(data):
    r=[]
    for split in ('train','dev'):
        rows=[x for x in data if x['split']==split and x['position']==1 and x['row']['eventful']]
        for token in sorted({x['target'] for x in rows if x['target']!=EOS}):
            selected=[x for x in rows if x['target'] in (EOS,token)]
            x=torch.stack([r['row']['read'] for r in selected]).double().numpy()
            y=np.asarray([1 if r['target']==EOS else -1 for r in selected])
            result=role_family_margin_hull(x,y,required_margin=.1,column_norm_cap=CAP,
                                          unambiguous_targets_declared=True)
            alpha=np.zeros(len(y))
            for a in result['support']:alpha[a['position_index']]=a['weight']
            recompute=2*CAP*np.linalg.norm(alpha@(x*y[:,None]))
            assert np.isclose(recompute,result['unbuffered_upper_bound'],rtol=1e-10,atol=1e-10)
            r.append({'split':split,'continuation_token':token,'positions':len(y),
                      'lower':result['relaxed_lower_bound'],'upper':result['relaxed_upper_bound'],
                      'status':result['status'],'support':result['support'],'independently_rechecked':True})
    return r


def run(seed=37,free_cases=2):
    core=make_owner(seed);anchor=data_sha256(core.export_runtime_state())
    base=core.spiking_language_loop.w_projector.detach().clone()
    records={'plain':[],'aligned':[]};case_receipts=[];free_checks=[]
    for c in cases():
        targets=core.encode_text(c.response)+[EOS]
        receipt={'case':vars(c),'arms':{}}
        for name,aligned in [('plain',False),('aligned',True)]:
            observed,result,sha=capture(core,c,aligned)
            assert sha==anchor and len(observed)==len(targets)
            for p,(r,t) in enumerate(zip(observed,targets)):
                assert r['prefix']==tuple(targets[:p])
                records[name].append({'family':c.family,'split':c.split,'role':c.role,'length':c.length,
                                      'position':p,'target':t,'row':r})
            receipt['arms'][name]={'outcome':result,'rows':[{'position':r['position'],'prefix':r['prefix'],
                'eventful':r['eventful'],'tick_ids':r['tick_ids'],'physical_sha':r['physical_sha'],
                'observation_sha':r['observation_sha'],'read_sha':data_sha256(r['read']),
                'logits_sha':data_sha256(r['logits'])} for r in observed]}
            if c.split=='dev' and len(free_checks)<2*free_cases:
                generated,free_out,raw=capture(core,c,aligned,free=True)
                comparisons=[]
                # Match original canonical prefix only where actual commits agree.
                for a,b in zip(generated,observed):
                    if a['prefix']!=b['prefix']:break
                    comparisons.append({'position':a['position'],'prefix':a['prefix'],
                        'feature_equal':torch.equal(a['feature'],b['feature']),
                        'logit_equal':torch.equal(a['logits'],b['logits']),
                        'physical_equal':a['physical_sha']==b['physical_sha']})
                replay=[]
                # Independently teacher-score exact native-selected prefix,
                # never a forced alternative. EOS is excluded from reference.
                surface=free_out['surface_ids'][:2]
                if surface and EOS not in surface:
                    text=' '.join(core.decode_token(t).strip() for t in surface)
                    assert core.encode_text(text)==surface
                    tf,_,sha=capture(core,replace(c,response=text),aligned)
                    assert sha==anchor
                    for a,b in zip(generated,tf):
                        if a['prefix']!=b['prefix']:break
                        replay.append({'position':a['position'],'prefix':a['prefix'],
                            'feature_equal':torch.equal(a['feature'],b['feature']),
                            'logit_equal':torch.equal(a['logits'],b['logits']),
                            'physical_equal':a['physical_sha']==b['physical_sha'],
                            'feature_l2':float((a['feature']-b['feature']).norm()),
                            'logit_l2':float((a['logits']-b['logits']).norm())})
                free_checks.append({'case':vars(c),'arm':name,'native_free':free_out,
                                    'canonical_matched':comparisons,'actual_prefix_replay':replay})
        case_receipts.append(receipt)
    report={}
    for name,data in records.items():
        comparisons=[]
        for split in ('train','dev'):
            for family,role in sorted({(x['family'],x['role']) for x in data if x['split']==split}):
                short,long=[next(x for x in data if x['family']==family and x['role']==role and
                                  x['length']==length and x['position']==1) for length in LENGTHS]
                comparisons.append({'family':family,'role':role,'split':split,**compare_same_prefix(short,long)})
        report[name]={'fit':fit_eval(data,base),'matched_short_long':comparisons,
                      'position1_hull':position1_hull(data),'native_data_sha':data_sha256(data),
                      'positions':len(data),'eventful':sum(r['row']['eventful'] for r in data)}
    assert data_sha256(core.export_runtime_state())==anchor and torch.equal(core.spiking_language_loop.w_projector,base)
    return {'seed':seed,'raw_anchor':anchor,'raw_restored':data_sha256(core.export_runtime_state()),
            'projector_sha':data_sha256(base),'cases':len(case_receipts),'case_receipts':case_receipts,
            'free_checks':free_checks,'arms':report,'scope':'independent synthetic actual native reads; no learning/installation'}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=37)
    p.add_argument('--free-cases',type=int,default=2);args=p.parse_args()
    torch.set_num_threads(1);print(json.dumps(run(args.seed,args.free_cases),sort_keys=True,allow_nan=False))
