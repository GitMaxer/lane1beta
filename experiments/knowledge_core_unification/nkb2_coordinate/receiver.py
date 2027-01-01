"""Prospective Y575 positive receiver localization with NKB1 source-only port.

Uses the unchanged fixed Y575 lexical qualification. No extra optimization,
no replacement owner, no forced token, no independent copy of Y575 factual M.
The diagnostic carrier derives from the live typed packet, and the empty NKB1
bank is intentional: this is *source transport*, not proven HKB page recall.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import time
import random

import numpy as np
import torch

from experiments.knowledge_core_unification.yellow.y575 import run as y575
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash, clocks, rng_pin
from experiments.knowledge_core_unification.yellow.y450.run import read
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore, HarmonicCode, Layout

SEEDS=(28461,28463)
MODES=('observe','CB','swap_CB','flat','gram_CB')


def named_vector(key,n):
    p=sha256(json.dumps(key,sort_keys=True).encode()).digest()
    return np.random.default_rng(int.from_bytes(p[:8],'little')).standard_normal(n)


def carrier(memory,key,layout):
    q=QualifiedPacket.issue(memory,key);packet=q.validate(memory)
    x=packet.h().ravel()
    # Fixed independent map; no lexical answer or fitted decoder weight input.
    P=np.random.default_rng(20270101).standard_normal((len(x),layout.roles[1]))
    h=HarmonicCode.from_fields(layout,(named_vector(key[5],layout.roles[0]),x@P,named_vector(key[:5]+key[6:],layout.roles[2])))
    return h,dict(proof=packet.source_pin,raw_sha=packet.h_sha,address=list(key),h=h.fingerprint)


def gram_sham(h):
    rg=np.random.default_rng(5752027)
    # Same orthogonal map for every source in each field; preserves H64 Gram.
    # TensorSketch pair Grams are *not* asserted invariant under this rotation.
    return HarmonicCode.from_fields(h.layout,[f @ np.linalg.qr(rg.normal(size=(len(f),len(f))))[0] for f in h.fields])


def run(seed,assets,directory,*,save_checkpoint=False):
    target=directory/f'{seed}-receiver.json';assert not target.exists()
    d=dict(seed=seed,status='waiting_qualification',planned_cases=4,planned_modes=list(MODES),attempts=[],physical_ticks=0)
    def save():
        tmp=target.with_suffix('.partial');tmp.write_text(json.dumps(d,allow_nan=False,separators=(',',':')));tmp.replace(target)
    save();live={};orig_route=y575.route;orig_count=y575.counted_observe

    @contextmanager
    def route(core,lex,session,receipts):
        live['session']=session
        with orig_route(core,lex,session,receipts):yield

    def count(core,cases,fit,receipts,ledger):
        baseline=orig_count(core,cases,fit,receipts,ledger)
        if ledger['name']!='held_C':return baseline
        _,ok,stats=y575.witnesses(core,baseline,cases)
        d['qualification']=dict(completed=ok,cases=stats,owner=state_hash(core),rng=rng_pin(),clock=clocks(core))
        if not ok:
            d['status']='positive_receiver_refused';save();return baseline
        d['status']='qualified_native_receiver';save()
        session=live['session'];layout=Layout();keys=[y575.key(c) for c in session['reserved']]
        # Read actual unique observed facts from sole Y575 memory, no new pages.
        hs={};proofs={}
        for k in keys:hs[k[5]],proofs[k[5]]=carrier(session['memory'],k,layout)
        assert len(hs)==2 and len({h.fingerprint for h in hs.values()})==2
        d['sources']=proofs;d['field_cosines']=[float(a@b) for a,b in zip(*[h.fields for h in hs.values()])]
        shams={k:gram_sham(h) for k,h in hs.items()}
        d['gram_residual']=max(abs(float(a@b)-float(c@e)) for a,b,c,e in zip(*[h.fields for h in hs.values()],*[h.fields for h in shams.values()]))
        bank=NativeKnowledgeCore(core.moe_cortex.n_columns,layout,capacity=2)
        before=bank.fingerprint();parent=state_hash(core);rp=rng_pin();clock=clocks(core);W=y575.data_sha256(core.spiking_language_loop.w_projector)
        d['bank_initial']=before;d['projector']=W
        if save_checkpoint:
            # Keep actual qualified physical owner state private for subsequent
            # localization; no chart/fact authority is serialized as live proof.
            checkpoint=directory/f'{seed}-qualified-runtime-local.pt'
            assert not checkpoint.exists()
            temp=checkpoint.with_suffix('.partial')
            torch.save(dict(runtime=core.export_runtime_state(),torch_rng=torch.random.get_rng_state(),
                            numpy_rng=np.random.get_state(),python_rng=random.getstate(),owner_sha=parent,
                            rng_sha=rp,clock=clock,projector_sha=W,source_proofs=proofs),temp)
            temp.replace(checkpoint)
            assert state_hash(core)==parent and rng_pin()==rp and clocks(core)==clock
            d['private_runtime_checkpoint']=dict(bytes=checkpoint.stat().st_size,restored=False,chart_not_serialized=True)
            save()
        for case in cases:
            other=next(k for k in hs if k!=case['source'])
            previous=[r for r in baseline['rows'] if r['id']==case['id']]
            for mode in MODES:
                h=hs[other] if mode=='swap_CB' else shams[case['source']] if mode=='gram_CB' else hs[case['source']]
                native_mode='CB' if mode in ('swap_CB','gram_CB') else mode
                assert state_hash(core)==parent and rng_pin()==rp and clocks(core)==clock
                actual=0;orig_tick=core.life.tick
                def tick(*a,**kw):
                    nonlocal actual
                    a0=clocks(core)
                    try:return orig_tick(*a,**kw)
                    finally:
                        end=clocks(core);assert end[0]-a0[0]==end[1]-a0[1]>=0;actual+=end[0]-a0[0]
                start=time.perf_counter();row=dict(case_id=case['id'],mode=mode,source=h.fingerprint,parent=parent,rng=rp,clock=clock,projector=W)
                try:
                    with scoped(core.life,'tick',tick),core.native_knowledge_session(bank,h,mode=native_mode,budget=2,max_gain=.1) as port:
                        result=read(core,[case],fit=False)
                    assert actual==result['report']['physical_ticks']
                    row.update(result=result,windows=port.windows,ambiguous=port.ambiguous,
                               same_decoder_rows=[x['x']['sha'] for x in result['rows']]==[x['x']['sha'] for x in previous],
                               same_score_rows=[x['scores_sha'] for x in result['rows']]==[x['scores_sha'] for x in previous])
                    _,success,st=y575.witnesses(core,result,[case]);row.update(completed=success,sequence=st)
                    assert state_hash(core)==parent and rng_pin()==rp and clocks(core)==clock and bank.fingerprint()==before and y575.data_sha256(core.spiking_language_loop.w_projector)==W
                    if mode=='observe':assert row['same_decoder_rows'] and row['same_score_rows'] and success
                    row['rollback_exact']=True
                except BaseException as ex:
                    row.update(error=type(ex).__name__+': '+str(ex));raise
                finally:
                    row.update(ticks=actual,elapsed_seconds=time.perf_counter()-start)
                    d['physical_ticks']+=actual;d['attempts'].append(row);save()
        d['status']='complete';d['bank_final']=bank.fingerprint();assert before==d['bank_final'] and not bank.pages;save()
        return baseline

    try:
        with scoped(y575,'route',route),scoped(y575,'counted_observe',count):y575.run(seed,assets,directory)
    except BaseException as ex:
        d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
    finally:
        if d['status']=='waiting_qualification':
            result=json.loads((directory/f'{seed}.json').read_text());d.update(status='fit_gate_refused',qualification_status=result['status']);save()
    print(seed,d['status'],d['physical_ticks'],len(d['attempts']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--save-checkpoint',action='store_true');a=p.parse_args();a.directory.mkdir(parents=True,exist_ok=True);run(a.seed,a.assets,a.directory,save_checkpoint=a.save_checkpoint)
