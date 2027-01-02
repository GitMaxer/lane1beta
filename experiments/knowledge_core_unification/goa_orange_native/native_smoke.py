"""Actual small Flat CPU transport integration, not trained semantics.

Uses the repository's existing actual tiny owner fixture/native lesson and free
query functions, nine registered tokens. Acquires each source through observed
native events; no direct synthetic Event injection. Compare stock, observe and
unmodified role_session vs the GOA bridge at unchanged parent state. The local
geometry selects known role addresses, not answer tokens. No source-specific
semantic advantage is asserted and no new native module bytes are changed.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import tempfile

import numpy as np
import torch

from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture
from experiments.knowledge_core_unification.decoupled_hdc_zap import native_audit as baseline
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from .role_bridge import prepare_native_read, open_native_read

SEEDS=(13023,13027)


def _sign(x):
    return x['tokens'],x['finish_reason'],x['ticks'],[p['frames'] for p in x['physical']],x['ca3_query']


def run_owner(seed,root):
    core=fixture.owner(seed,root)
    try:
        return _run_owner(core,seed)
    finally:
        core.close()


def _run_owner(core,seed):
    core.ba44_syntax_enabled=True
    core.ba44_syntax_gain=float(core.ba44_syntax_bridge.SNN_SYNTAX_GAIN)
    core.life.cfg.ticks_per_token=4
    core.life.cfg.language_full_window=True
    bank=NativeKnowledgeCore(2,Layout())
    view=CoordinateView(core,bank)
    rng=np.random.default_rng(seed+41)
    codes=[HarmonicCode.from_fields(bank.layout,[rng.normal(size=n) for n in bank.layout.roles]) for _ in range(2)]
    mapping=(6,7)
    training=[];ticks=0
    for i,(h,key) in enumerate(zip(codes,baseline.A_TRAIN,strict=True)):
        with core.native_knowledge_session(bank,h,mode='observe',budget=2) as session:
            row=baseline._train_lesson(core,None,'stock',key,mapping,1+i,'A')
        status=session.learn_observed(f'actual-{i}') if row['updates'] else 'native_no_update'
        training.append(dict(status=status,ticks=row['ticks'],updates=row['updates'],source=h.fingerprint))
        ticks+=row['ticks']
    initial=bank.fingerprint(); pages=bank.pages
    if not pages:
        return dict(seed=seed,status='no_acquired_page',training=training,physical_ticks=ticks)
    p=pages[0];o=pages[-1]
    refs=(view.address(p.key,'object'),view.address(o.key,'relation'),view.address(p.key,'context'))
    adapter=NKB2GeometryPort(core,bank,view)
    prepared=prepare_native_read(adapter,refs,atlas_digest='a'*64)  # diagnostic selection ID only
    before=capture_native_checkpoint(core)
    cases=[]
    for key in (baseline.A_TRAIN[0],baseline.A_HELD[0]):
        row0=baseline._run_free(core,None,'stock',key,mapping);ticks+=row0['ticks']
        begin=perf_counter_ns()
        with open_native_read(adapter,prepared,mode='observe',budget=2) as opts:
            observe=baseline._run_free(core,None,'stock',key,mapping)
        observe_ns=perf_counter_ns()-begin; ticks+=observe['ticks']
        assert _sign(observe)==_sign(row0),'observe altered the stock native path'
        assert opts[0].count_effective_joins==0
        begin=perf_counter_ns()
        with adapter.open(prepared.lease,mode='CB',budget=2,record_dendrites=False) as base_receipt:
            original=baseline._run_free(core,None,'stock',key,mapping)
        baseline_ns=perf_counter_ns()-begin; ticks+=original['ticks']
        begin=perf_counter_ns()
        with open_native_read(adapter,prepared,mode='CB',budget=2) as receipts:
            bridged=baseline._run_free(core,None,'stock',key,mapping)
        bridge_ns=perf_counter_ns()-begin; ticks+=bridged['ticks']
        assert _sign(bridged)==_sign(original),'bridge changed the existing native readout route'
        r=receipts[0]
        # Every attempted pulse has the exact role/source/tick and dose of the
        # existing role session, including zero and unjoined observations.
        expected=[(w['position'],d['tick'],d['zone'],d['record'],d['kind'],d['geometry'],d['dose'])
                  for w in base_receipt for d in w['deliveries']]
        actual=[(w.position,d.tick,d.role.zone,d.role.key,d.role.role,d.role.lane_sha,d.dose)
                for w in r.windows for d in w.exposures]
        assert actual==expected,'role-time delivery mismatch'
        assert bank.fingerprint()==initial and capture_native_checkpoint(core)==before
        cases.append(dict(prompt=row0['prompt'],same_stock_observe=True,same_role_path=True,
                          role_rows=len(actual),effective_joins=r.count_effective_joins,
                          operator_calls=r.operator_calls,
                          stock_tokens=row0['tokens'],stock_finish=row0['finish_reason'],
                          bridge_tokens=bridged['tokens'],bridge_finish=bridged['finish_reason'],
                          physical_ticks=[row0['ticks'],observe['ticks'],original['ticks'],bridged['ticks']],
                          deferred_roles=sum(len(w.deferred) for w in r.windows),
                          observed_roles=sorted({x for w in r.windows for x in w.joined_roles}),
                          baseline_ns=baseline_ns,bridge_ns=bridge_ns,observe_ns=observe_ns,
                          full_receipt_bytes=len(json.dumps(asdict(r),sort_keys=True,separators=(',', ':'),allow_nan=False).encode()),
                          compact_receipt_bytes=len(r.wire()),receipt=json.loads(r.wire())))
    return dict(seed=seed,status='complete',training=training,physical_ticks=ticks,
                page_count=len(pages),mixed=len({p.key for p in prepared.role_pins})>1,
                native_state_unchanged=True,bank_unchanged=True,cases=cases)


def run():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        (root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in baseline.VOCAB}))
        (root/'merges.txt').write_text('#version: 0.2\n')
        rows=[run_owner(seed,root) for seed in SEEDS]
    cases=[x for r in rows for x in r.get('cases',())]
    return dict(scope='actual tiny Flat transport, not lexical or full GPT2/native semantic qualification',
                torch=torch.__version__,seeds=list(SEEDS),rows=rows,
                summary=dict(owner_count=len(rows),completed=sum(r['status']=='complete' for r in rows),
                             physically_acquired_pages=sum(r.get('page_count',0) for r in rows),
                             mixed_owners=sum(bool(r.get('mixed')) for r in rows),
                             stock_observe_exact=sum(c['same_stock_observe'] for c in cases),
                             original_role_bridge_exact=sum(c['same_role_path'] for c in cases),
                             role_rows=sum(c['role_rows'] for c in cases),
                             effective_joins=sum(c['effective_joins'] for c in cases),
                             physical_ticks=sum(r['physical_ticks'] for r in rows),
                             full_receipt_bytes=sum(c['full_receipt_bytes'] for c in cases),
                             compact_receipt_bytes=sum(c['compact_receipt_bytes'] for c in cases),
                             median_bridge_ns=median(c['bridge_ns'] for c in cases) if cases else None,
                             median_original_role_ns=median(c['baseline_ns'] for c in cases) if cases else None))


if __name__=='__main__':
    print(json.dumps(run(),allow_nan=False))
