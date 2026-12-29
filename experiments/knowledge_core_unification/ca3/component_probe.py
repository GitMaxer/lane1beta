"""Detached EC→DG→CA3 causal coordinate audit; synthetic source evidence only."""
from __future__ import annotations
import argparse,copy,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree


def digest(h):return data_sha256(export_runtime_tree(h))
def sha(x):return data_sha256(x)
def unit(x):return F.normalize(x,dim=0)
def coordinate(a,b,mode):
    # Same 64D dimension, same RMS and entity vectors; no answer token.
    if mode=='bag':return unit(torch.cat((a+b,a+b)))
    if mode=='ordered':return unit(torch.cat((a,b)))
    raise ValueError('unsupported coordinate')


def observe(anchor,x,sham=False):
    """Actual waking read on disposable copy, matched phase/chemistry/steps."""
    h=copy.deepcopy(anchor)
    if sham:
        # Fixed reversal is a conjugate: same weight spectrum/Frobenius norm.
        p=torch.arange(h.cfg.n_ca3-1,-1,-1)
        h.w_ca3=h.w_ca3[p][:,p].contiguous()
    before=h.tick_n
    out=h.step(x,ach=.8,adenosine=.2,learn=False)
    pre=torch.relu(h.dg_to_ca3_sparse(out.dg))*(.5+.5*.8)
    assert h.tick_n==before+1 and h.n_stored==anchor.n_stored
    return dict(ec=out.ec.flatten().clone(),dg=out.dg.flatten().clone(),pre=pre.flatten().clone(),post=out.ca3.flatten().clone(),
                recurrent_rms=float(h.w_ca3.norm()),steps=h.ca3_metrics()['n_steps'],mismatch=out.mismatch,clock=h.tick_n)


def score(x,bank):
    # Fixed independent oracle uses the actual stored bipolar source code.
    if x.dtype!=torch.float32:raise ValueError('native dtype required')
    bits=(x>=x.mean()) if not bool(((x==0)|(x==1)).all()) else x.bool()
    return [float((bits==b).float().mean()) for b in bank]


def margin(scores,owner):return scores[owner]-max(v for i,v in enumerate(scores) if i!=owner)
def noisy(x,g,amount):
    n=torch.randn(x.shape,generator=g);n=unit(n-(n@x)*x)
    return unit(x+amount*n)


def run(seed=71,pairs=8,noise=(0.,.25,.5)):
    if not 1<=pairs<=16:raise ValueError('bounded pairs')
    rng=torch.get_rng_state().clone();py=random.getstate();np_rng=np.random.get_state()
    g=torch.Generator().manual_seed(seed+500);base=Hippocampus(HippocampusCfg(),seed=seed)
    base_digest=digest(base);base_rng=base._rng.get_state().clone();panels=[]
    for i in range(pairs):
        a,b=[unit(torch.randn(32,generator=g)) for _ in range(2)]
        other=[unit(torch.randn(32,generator=g)) for _ in range(2)]
        # Same noise direction for both modes is generated from same seed per case.
        for mode in ('bag','ordered'):
            x=[coordinate(a,b,mode),coordinate(b,a,mode)];unknown=coordinate(*other,mode)
            h=copy.deepcopy(base);anchor_obs=[observe(base,v) for v in x]
            for obs in anchor_obs:
                h.reset_ca3_sequence();h.ca3_store(obs['pre'])
            h.reset_ca3_sequence();bank=[h._binarize(o['pre'])>0 for o in anchor_obs];before=digest(h);hrng=h._rng.get_state().clone()
            comparisons=[]
            for owner,src in enumerate(x):
                for amount in noise:
                    ng=torch.Generator().manual_seed(seed*10000+i*100+owner*10+int(amount*4))
                    q=noisy(src,ng,amount);actual=observe(h,q);sham=observe(h,q,True)
                    s0=score(actual['pre'],bank);s1=score(actual['post'],bank);sn=score(sham['post'],bank)
                    comparisons.append(dict(owner=owner,noise=amount,input_sha=sha(q),energy=float(q.square().sum()),
                        ec_sha=sha(actual['ec']),dg_sha=sha(actual['dg']),pre_sha=sha(actual['pre']),post_sha=sha(actual['post']),
                        pre=s0,post=s1,sham=sn,pre_margin=margin(s0,owner),post_margin=margin(s1,owner),sham_margin=margin(sn,owner),
                        bank_frob=actual['recurrent_rms'],sham_frob=sham['recurrent_rms'],steps=actual['steps'],sham_steps=sham['steps']))
            u=observe(h,unknown);us=score(u['post'],bank)
            # Source identity/role occurrence must be independently attested;
            # high nearest-row margin on unknown input does not establish it.
            assert digest(h)==before and torch.equal(h._rng.get_state(),hrng) and h.tick_n==base.tick_n
            panels.append(dict(pair=i,mode=mode,source_equal=torch.equal(x[0],x[1]),ec_equal=torch.equal(anchor_obs[0]['ec'],anchor_obs[1]['ec']),
                dg_equal=torch.equal(anchor_obs[0]['dg'],anchor_obs[1]['dg']),ca3_pre_equal=torch.equal(bank[0],bank[1]),
                known=comparisons,unknown=dict(scores=us,margin=abs(us[0]-us[1]),admitted=False,reason='missing_independent_source_occurrence_evidence'),
                owner_unchanged=True,bank_sha=before,clock=h.tick_n))
    assert digest(base)==base_digest and torch.equal(base._rng.get_state(),base_rng) and torch.equal(torch.get_rng_state(),rng) and random.getstate()==py
    now=np.random.get_state();assert now[0]==np_rng[0] and np.array_equal(now[1],np_rng[1]) and now[2:]==np_rng[2:]
    return dict(seed=seed,panels=panels,base_sha=base_digest,clock=base.tick_n,global_rng_unchanged=True)


def aggregate(runs):
    result={}
    for mode in ('bag','ordered'):
        p=[p for r in runs for p in r['panels'] if p['mode']==mode];k=[k for v in p for k in v['known']]
        result[mode]=dict(pair_count=len(p),source_alias=sum(x['source_equal'] for x in p),ec_alias=sum(x['ec_equal'] for x in p),dg_alias=sum(x['dg_equal'] for x in p),pre_code_alias=sum(x['ca3_pre_equal'] for x in p),
            input_energy_max_error=max(abs(x['energy']-1.) for x in k),frob_match_max_error=max(abs(x['bank_frob']-x['sham_frob']) for x in k),
            by_noise={str(n):dict(n=len([x for x in k if x['noise']==n]),**{c:sum(x[c+'_margin']>0 for x in k if x['noise']==n) for c in ('pre','post','sham')}) for n in sorted(set(x['noise'] for x in k))},
            unknown_nonzero_margin=sum(x['unknown']['margin']>0 for x in p),unknown_admitted=0)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise ValueError('refuse existing report')
    torch.set_num_threads(1);t=time.monotonic();runs=[run(s) for s in (71,73,83)]
    source=Path(__import__('ziwago.memory.hippocampus',fromlist=['']).__file__)
    report=dict(status='COMPONENT_ONLY_NOT_ACCEPTED',native_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),summary=aggregate(runs),runs=runs,
                seconds=time.monotonic()-t,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,release_permitted=False)
    with a.out.open('x') as f:json.dump(report,f,allow_nan=False)
    print(report['summary'],report['peak_rss_mib'])

if __name__=='__main__':main()
