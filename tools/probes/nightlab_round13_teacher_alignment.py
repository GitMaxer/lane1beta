"""Offline family-held-out linear readout diagnostic on actual native receipts.

A synthetic query role is declared by the input grammar, not derived from its
answer. The optional native role gate is an observational arm; nothing is
installed or trained in the living organism. No useful language claim.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass, replace
from contextlib import contextmanager
import json
from unittest.mock import patch
import torch

from tools.probes.nightlab_round05_native_response import fixture
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.trace_capture import capture_native_observations

VOCAB=32
EOS=31
ENTITIES=('alpha','beta','gamma','delta')
WORDS={w:i+1 for i,w in enumerate(ENTITIES)}|{'gives':8,'shows':9,'query':16,'agent':17,'recipient':18}
WORDS.update({f'scene{i}':20+i for i in range(8)})
WORDS.update({f'tok{i}':i for i in range(EOS) if i not in WORDS.values()})
# Role/query identity is distinct from the answer. Each role has identical
# marginal filler distribution in train and dev (balanced within each split).
PAIRS=(('alpha','beta'),('beta','alpha'),('gamma','delta'),('delta','gamma'),
       ('alpha','gamma'),('gamma','alpha'),('beta','delta'),('delta','beta'))
SPLIT=('train',)*4+('dev',)*4
ROLES=('agent','recipient')


@dataclass(frozen=True)
class Case:
    family:str
    split:str
    prompt:str
    role:str
    response:str


def cases():
    # Prompts include both candidates; requested role only determines the
    # relation to use. Train/dev are distinct scene and event-pair families.
    return tuple(Case(f'scene{i}',SPLIT[i],
                     f'scene{i} {a} {"gives" if i%2==0 else "shows"} {b} query {role}',
                     role,a if role=='agent' else b)
                 for i,(a,b) in enumerate(PAIRS) for role in ROLES)


def prompt_role(prompt):
    """Fixed grammar; no labels and no answer access."""
    tokens=prompt.split()
    if len(tokens)!=6 or tokens[-2]!='query' or tokens[-1] not in ROLES:
        raise ValueError('unsupported synthetic role declaration')
    return tokens[-1]


def role_code(prompt):
    role=prompt_role(prompt)
    x=torch.zeros(8,256)
    base=0 if role=='agent' else 128
    for m in range(8):x[m,base+5*m:base+5*m+5]=1
    return x


def owner(seed=19):
    core=fixture(seed,capacitance=.1,ff_strength=2.,dwell=3)
    # Stand-in exact text codec; every synthetic token has a unique native ID.
    # This is not a real BPE vocabulary or pretrained language model.
    core.encode_text=lambda text:[WORDS[w] for w in text.lower().split()]
    core._id_to_token_raw={v:(' '+k) for k,v in WORDS.items()}
    core._id_to_token_raw[EOS]='<|endoftext|>'
    for i in range(VOCAB):core.dendritic_plateau_readout._ensure_token_col(i)
    return core


@contextmanager
def observe(core,prompt,aligned):
    """Observe actual distribution; trace is prompt-only, only at onset."""
    native=type(core)._language_token_distribution;rows=[]
    code=role_code(prompt) if aligned else None
    loop=core.spiking_language_loop
    def wrapper(self,q,prefix,pos,*args,**kwargs):
        assert self is core
        assert loop._active_role_aligned_trace is None
        loop._active_role_aligned_trace=code if pos==0 else None
        try:
            tokens,logits,out,l5=native(self,q,prefix,pos,*args,**kwargs)
            feature=loop.last_features.detach().cpu().clone()
            read=loop.decoder_input(feature).detach().cpu().clone()
            if loop.last_spike_nonzero:
                assert torch.equal(read@loop.w_projector,logits), 'captured score not direct native projector'
            rows.append({'position':pos,'prefix':tuple(prefix),'tokens':tuple(tokens),
                         'logits':logits.detach().cpu().clone(),
                         'features':feature,'read':read,
                         'physical_sha':data_sha256([(f.tick_id,f.active_zone_ids,f.mesh_final_source,
                             f.mesh_activity,f.zone_afferents,f.spikes_by_zone) for f in out.zone_event_frames]),
                         'tick_ids':tuple(f.tick_id for f in out.zone_event_frames),
                         'eventful':bool(loop.last_spike_nonzero)})
            return tokens,logits,out,l5
        finally:loop._active_role_aligned_trace=None
    with patch.object(type(core),'_language_token_distribution',wrapper):
        yield rows


def capture(core,case,aligned,free=False):
    anchor=data_sha256(core.export_runtime_state())
    loop=core.spiking_language_loop
    if free:
        with core.evaluation_context():
            with observe(core,case.prompt,aligned) as rows,capture_native_observations(loop,verify_destination_support=True) as cap:
                result=core.pure_neural_generate_response(case.prompt,max_tokens=2,release_adaptation=False)
        outcome={'decision_ids':result['selected_decoder_decision_token_ids'],
                 'surface_ids':result['selected_surface_token_ids'],'finish':result['generation_finish_reason']}
    else:
        with observe(core,case.prompt,aligned) as rows,capture_native_observations(loop,verify_destination_support=True) as cap:
            result=core.teacher_forced_likelihood(case.prompt,case.response,native_trace_diagnostics=True)
        assert result['available'] and result['termination']['available']
        outcome={'predicted_token_ids':result['predicted_token_ids'],'termination':result['termination'],
                 'physical_ticks':result['measured_physical_ticks']}
    if data_sha256(core.export_runtime_state())!=anchor:
        raise RuntimeError('exact native rollback mismatch')
    assert len(rows)==len(cap.observations)
    for row,ob in zip(rows,cap.observations):
        assert row['tick_ids']==ob.tick_ids and row['eventful']==ob.eventful
        assert torch.equal(row['features'],ob.post_role)
        assert (ob.role_trace is not None)==(aligned and row['position']==0)
        row.update(pre_role=ob.pre_role,mesh_bins=ob.mesh_bins,role_trace=ob.role_trace,
                   observed_sha=data_sha256(vars(ob)))
        assert row['tokens']==tuple(range(VOCAB)), 'unexpected native vocabulary'
    return rows,outcome,anchor


def metrics(scores,target,positions,eventful):
    out={}
    for name,mask in [('content',positions==0),('termination',positions==1)]:
        total=int(mask.sum());mask=mask&eventful
        s=scores[mask];y=target[mask]
        if not len(y):
            out[name]={'total':total,'eventful':0,'top1':0,'rank_mean':None,'margin_mean':None}
            continue
        selected=s.gather(1,y[:,None])[:,0]
        columns=torch.arange(s.shape[1])
        rank=1+(s>selected[:,None]).sum(1)+((s==selected[:,None])&(columns<y[:,None])).sum(1)
        other=s.clone();other.scatter_(1,y[:,None],float('-inf'))
        margin=selected-other.max(1).values
        out[name]={'total':total,'eventful':len(y),'top1':int((rank==1).sum()),
            'rank_mean':float(rank.double().mean()),'margin_mean':float(margin.mean()),
            'premature_eos':int(((s.argmax(1)==EOS)&(y!=EOS)).sum()),
            'eos_recall_count':int(((s.argmax(1)==EOS)&(y==EOS)).sum())}
    return out


def fit_ridge(x,y,*,ridge=.01):
    """External unconstrained diagnostic (no installed or normalized columns)."""
    x=x.double()
    target=torch.nn.functional.one_hot(y,VOCAB).double()
    gram=x@x.T
    return x.T@torch.linalg.solve(gram+ridge*torch.eye(len(x),dtype=x.dtype),target)


def offline(rows,arm):
    # Targets attached only after observations; never included in X.
    train=[r for r in rows if r['split']=='train'];dev=[r for r in rows if r['split']=='dev']
    assert {r['family'] for r in train}.isdisjoint({r['family'] for r in dev})
    def tensors(rs):
        x=torch.stack([r[arm]['read'] for r in rs]).double()
        y=torch.tensor([r['target'] for r in rs]);p=torch.tensor([r['position'] for r in rs])
        event=torch.tensor([r[arm]['eventful'] for r in rs])
        return x,y,p,event
    tx,ty,tp,te=tensors(train);dx,dy,dp,de=tensors(dev)
    weights=fit_ridge(tx[te],ty[te])
    report={'train_families':sorted({r['family'] for r in train}),'dev_families':sorted({r['family'] for r in dev}),
       'train_rank':int(torch.linalg.matrix_rank(tx[te])),
       'weights_sha':data_sha256(weights),'weight_norm':float(weights.norm()),
       'train':metrics(tx@weights,ty,tp,te),'dev':metrics(dx@weights,dy,dp,de),
       'native_train':metrics(torch.stack([r[arm]['logits'] for r in train]),ty,tp,te),
       'native_dev':metrics(torch.stack([r[arm]['logits'] for r in dev]),dy,dp,de)}
    # Counterfactual role-only control: no content identity in the features.
    # It diagnoses whether the semantic annotation is itself a label proxy.
    role_x=torch.tensor([[int(r['role']=='agent'),int(r['role']=='recipient'),int(r['position']==1)] for r in train],dtype=torch.double)
    role_d=torch.tensor([[int(r['role']=='agent'),int(r['role']=='recipient'),int(r['position']==1)] for r in dev],dtype=torch.double)
    role_w=fit_ridge(role_x[te],ty[te])
    report['role_only_dev']=metrics(role_d@role_w,dy,dp,de)
    return report


def run(seed=19,free_cases=2):
    core=owner(seed);anchor=data_sha256(core.export_runtime_state())
    data=[];receipt=[];free_results=[]
    for ix,c in enumerate(cases()):
        plain,p_result,p_sha=capture(core,c,False)
        aligned,a_result,a_sha=capture(core,c,True)
        assert p_sha==a_sha==anchor
        assert [x['prefix'] for x in plain]==[x['prefix'] for x in aligned]==[(),(WORDS[c.response],)]
        pair=[]
        for i,(p,a) in enumerate(zip(plain,aligned)):
            data.append({'family':c.family,'split':c.split,'role':c.role,'position':i,
                         'target':WORDS[c.response] if i==0 else EOS,'plain':p,'aligned':a})
            pair.append({'position':i,'prefix':list(p['prefix']),
                         'tick_ids_plain':p['tick_ids'],'tick_ids_aligned':a['tick_ids'],
                         'physical_equal':p['physical_sha']==a['physical_sha'],
                         'pre_role_equal':torch.equal(p['pre_role'],a['pre_role']),
                         'eventful_both':p['eventful'] and a['eventful'],
                         'feature_l2':float((p['features']-a['features']).norm()),
                         'logit_l2':float((p['logits']-a['logits']).norm()),
                         'block_l2':[float((p['features'][lo:hi]-a['features'][lo:hi]).norm()) for lo,hi in ((0,64),(64,128),(128,384),(384,512),(512,516))],
                         'plain_observation_sha':p['observed_sha'],'aligned_observation_sha':a['observed_sha'],
                         'plain_features_sha':data_sha256(p['features']),'aligned_features_sha':data_sha256(a['features']),
                         'plain_logits_sha':data_sha256(p['logits']),'aligned_logits_sha':data_sha256(a['logits']),
                         'plain_read_sha':data_sha256(p['read']),'aligned_read_sha':data_sha256(a['read'])})
        receipt.append({'case':vars(c),'plain':p_result,'aligned':a_result,'pair':pair,'rollback':anchor})
        if c.split=='dev' and len(free_results)<2*free_cases:
            for arm,tf in ((False,plain),(True,aligned)):
                observed,outcome,sha=capture(core,c,arm,free=True)
                comparisons=[]
                for x,y in zip(observed,tf):
                    # Only compare exactly matching already-committed prefixes.
                    if x['prefix']!=y['prefix']:break
                    comparisons.append({'position':x['position'],'prefix':list(x['prefix']),
                       'features_equal':torch.equal(x['features'],y['features']),
                       'logits_equal':torch.equal(x['logits'],y['logits']),
                       'physical_equal':x['physical_sha']==y['physical_sha']})
                # Separate teacher diagnostic following the native free prefix,
                # not the corpus target. The original observation and fitted
                # corpus remain untouched. Only positions sharing exact
                # committed prefixes are compared.
                replay=[]
                surface=outcome['surface_ids']
                if surface and surface[0]!=EOS:
                    native_prefix_text=core.decode_token(surface[0]).strip()
                    assert core.encode_text(native_prefix_text)==[surface[0]]
                    ref=replace(c,response=native_prefix_text)
                    replay_rows,_,replay_sha=capture(core,ref,arm)
                    assert replay_sha==anchor
                    for x,y in zip(observed,replay_rows):
                        if x['prefix']!=y['prefix']:break
                        replay.append({'position':x['position'],'prefix':list(x['prefix']),
                           'features_equal':torch.equal(x['features'],y['features']),
                           'logits_equal':torch.equal(x['logits'],y['logits']),
                           'physical_equal':x['physical_sha']==y['physical_sha'],
                           'feature_l2':float((x['features']-y['features']).norm()),
                           'logit_l2':float((x['logits']-y['logits']).norm())})
                free_results.append({'case':vars(c),'aligned':arm,'outcome':outcome,'matched_prefix':comparisons,
                                     'native_prefix_replay':replay,'rollback':sha})

    assert data_sha256(core.export_runtime_state())==anchor
    assert {c.prompt for c in cases() if c.split=='train'}.isdisjoint({c.prompt for c in cases() if c.split=='dev'})
    return {'anchor':anchor,'restored':data_sha256(core.export_runtime_state()),'seed':seed,
            'case_count':len(receipt),'rows':len(data),'receipts':receipt,'free_checks':free_results,
            'offline':{arm:offline(data,arm) for arm in ('plain','aligned')},
            'native_data_sha':data_sha256(data),'role_balance':{s:{r:{e:sum(c.split==s and c.role==r and c.response==e for c in cases()) for e in ENTITIES} for r in ROLES} for s in ('train','dev')},
            'scope':'synthetic explicit grammar; no installation or language quality claim'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=19);p.add_argument('--free-cases',type=int,default=2);args=p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(run(args.seed,args.free_cases),sort_keys=True,allow_nan=False))
