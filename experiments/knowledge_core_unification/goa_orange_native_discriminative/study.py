"""N6 prospective stock-only A→B discriminative qualification.

Fresh independent native fixture owners; original public ten-lesson schedule.
No GOA, HKB, decoder/weights modifications, recovery, forced token or source
chart. Two supported native dwell settings are frozen before execution. If
stock does not qualify, there is no GOA semantic comparison.
"""
from contextlib import contextmanager
from pathlib import Path
import json, tempfile
import numpy as np
import torch
from experiments.knowledge_core_unification.goa_orange_native_positive import positive as n4
from experiments.knowledge_core_unification.decoupled_hdc_zap import native_audit as baseline
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint

SOURCE='427fae95b32b3f873c426a2949126a7c988714be'
N4_SOURCE='5328df2f93b3cc7caf5d1fc5008a4d2d74ba33b3'
SEEDS=(13211,13213,13217)
ARMS=('adaptive4','full4')
ALL_KEYS=baseline.A_TRAIN+baseline.A_HELD+baseline.B_TRAIN+baseline.B_HELD
A_KEYS=baseline.A_TRAIN+baseline.A_HELD
HELD=baseline.A_HELD+baseline.B_HELD


def schedule(seed):
    wave=0
    for stage,train in (('A',baseline.A_TRAIN),('B',baseline.B_TRAIN)):
        for repeat in range(baseline.EPOCHS[stage]):
            for i in np.random.default_rng(seed+repeat+(1000 if stage=='B' else 0)).permutation(len(train)):
                wave+=1;yield wave,stage,train[int(i)]


@contextmanager
def observed_features(owner):
    # Observe the actual native decoder's returned row and already realized
    # feature tensor. No projector/feature/score mutation, not a second decoder.
    old=owner._language_token_distribution;had='_language_token_distribution'in owner.__dict__;previous=owner.__dict__.get('_language_token_distribution');rows=[]
    def wrapped(q,prefix,pos,*a,**kw):
        out=old(q,prefix,pos,*a,**kw);loop=owner.spiking_language_loop;f=n4.n2._array(loop.last_features);x=n4.n2._array(loop.decoder_input(loop.last_features))
        rows.append(dict(position=int(pos),prefix=list(map(int,prefix)),actual_query=n4.digest(q),raw_feature_sha=n4.digest(f),decoder_feature_sha=n4.digest(x),feature_norm=float(np.linalg.norm(x.astype(float))),decoder_features=x.tolist(),event=bool(loop.last_spike_nonzero)))
        return out
    setattr(owner,'_language_token_distribution',wrapped)
    try:yield rows
    finally:
        if had:setattr(owner,'_language_token_distribution',previous)
        else:delattr(owner,'_language_token_distribution')


def read(owner,key,mapping,parity=False):
    before=capture_native_checkpoint(owner);rng=n4.n2._pin_rng();weight=n4.fixture.weight_sha(owner)
    with observed_features(owner)as fs:r=n4.score_read(owner,key)
    assert len(fs)==len(r['scores']) and all((f['position'],f['prefix'],f['event'])==(s['position'],s['prefix'],s['event'])for f,s in zip(fs,r['scores'],strict=True))
    r['features']=fs;r['qualification']=n4.evaluate(r,baseline.target(key,mapping));r['held']=key in HELD
    ticks=r['ticks']
    if parity:
        stock=baseline._run_free(owner,None,'stock',key,mapping);ticks+=stock['ticks']
        r['historical_stock_observer_exact']=n4.free_sig(r)==n4.free_sig(stock)
        assert r['historical_stock_observer_exact']
    assert capture_native_checkpoint(owner)==before and n4.n2._pin_rng()==rng and n4.fixture.weight_sha(owner)==weight
    return n4.public_read(r),ticks


def stock_gate(a,b):
    old={r['prompt']:r for r in a if r['qualification']['qualified']};now={r['prompt']:r for r in b};
    old_classes=sorted({r['qualification']['expected']for r in old.values()})
    retained=[k for k in old if k in now and now[k]['qualification']['qualified'] and (now[k]['tokens'],now[k]['finish'])==(old[k]['tokens'],old[k]['finish'])]
    new=[r for r in b if r['qualification']['qualified']]
    terminal_classes=sorted({r['qualification']['expected']for r in new});held_classes=sorted({r['qualification']['expected']for r in new if r['held']})
    discriminative_a=len(old_classes)>=2;discriminative_b=len(terminal_classes)>=2
    retention_exact=bool(old)and len(retained)==len(old)
    qualified=discriminative_a and discriminative_b and retention_exact and len(held_classes)>=2
    return dict(qualified=qualified,old_positive=sorted(old),old_distinct_labels=old_classes,old_retained=sorted(retained),old_exact_retention=retention_exact,
                terminal_positive=[r['prompt']for r in new],terminal_distinct_labels=terminal_classes,terminal_held_labels=held_classes,discriminative_a=discriminative_a,discriminative_b=discriminative_b)


def owner_arm(seed,arm,root):
    assert arm in ARMS;owner=n4.setup(seed,root);owner.life.cfg.language_full_window=arm=='full4';owner.life.cfg.validate_controls();mapping=n4.mapping_for(seed)
    try:
        initial=capture_native_checkpoint(owner);initial_w=n4.fixture.weight_sha(owner);ticks=0;rows={};training=[]
        cold=[]
        for key in A_KEYS:
            r,t=read(owner,key,mapping,parity=key==baseline.A_HELD[0]);cold.append(r);ticks+=t
        rows['cold']=cold
        assert capture_native_checkpoint(owner)==initial
        stages=list(schedule(seed))
        for stage,keys in (('A',A_KEYS),('B',ALL_KEYS)):
            for wave,s,key in stages:
                if s!=stage:continue
                row=baseline._train_lesson(owner,None,'stock',key,mapping,wave,stage);ticks+=row['ticks'];training.append(dict(wave=wave,stage=stage,source=key,expected=baseline.target(key,mapping),row=row))
            stage_pin=capture_native_checkpoint(owner);stage_weight=n4.fixture.weight_sha(owner);out=[]
            for key in keys:
                r,t=read(owner,key,mapping,parity=key==baseline.A_HELD[0]);out.append(r);ticks+=t
            assert capture_native_checkpoint(owner)==stage_pin and stage_weight==n4.fixture.weight_sha(owner)
            rows[stage]=out
        return dict(seed=seed,arm=arm,initial=initial.state['runtime_sha256'],initial_weight=initial_w,final_weight=n4.fixture.weight_sha(owner),mapping=mapping,training=training,rows=rows,gate=stock_gate(rows['A'],rows['B']),physical_ticks=ticks)
    finally:owner.close()


def run(seed,arm):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory()as td:
        root=n4._root(td);row=owner_arm(seed,arm,root)
    return dict(source=SOURCE,n4_source=N4_SOURCE,rows=[row],physical_ticks=row['physical_ticks'])


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--arm',choices=ARMS,required=True);a=p.parse_args()
    print(json.dumps(run(a.seed,a.arm),allow_nan=False))
