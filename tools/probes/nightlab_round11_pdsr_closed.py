"""Read-only native PDSR counterfactual: isolate final gate, not GEMM or physics."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import inspect
import json
import random
import statistics
import textwrap
import time

import numpy as np
import torch

import ziwago.core.synapse as synmod
from ziwago.core.synapse import GenesisSynapse, USSynapseCfg
from ziwago.cortex.column import _column_drive
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def raw_digest(value):
    return data_sha256(export_runtime_tree(value))


def signed_gate(drive, gate):
    """Select open values, preserve finite legacy closed sign; no arithmetic Inf*0."""
    return torch.where(gate, drive, torch.copysign(torch.zeros_like(drive), drive))


@contextmanager
def alternative(mode):
    # Keep exact native pre-validation, weight ownership, GEMM shape, counters.
    # This alternative exists only in this offline probe's process.
    old = GenesisSynapse.drive_pdsr
    source = textwrap.dedent(inspect.getsource(old))
    substitutions = {
        'out = out_sub * post_open_by_sample.to(out_sub.dtype)':
            'out = _probe_gate(out_sub, post_open_by_sample)',
        'out_sub = out_sub * post_open_by_sample.index_select(1, idx_post).to(out_sub.dtype)':
            'out_sub = _probe_gate(out_sub, post_open_by_sample.index_select(1, idx_post))',
    }
    assert source.count(next(iter(substitutions))) == 2
    assert source.count(list(substitutions)[1]) == 1
    for a,b in substitutions.items():
        source = source.replace(a,b)
    env = dict(vars(synmod))
    env['_probe_gate'] = signed_gate if mode=='signed' else lambda x,g: torch.where(g,x,torch.zeros_like(x))
    exec(compile(source,'<offline PDSR gate alternative>','exec'),env)
    GenesisSynapse.drive_pdsr = env['drive_pdsr']
    try:
        yield
    finally:
        GenesisSynapse.drive_pdsr = old


def owner(npre=8,npost=8,telemetry=False):
    s = GenesisSynapse(npre,npost,USSynapseCfg(density=1.),seed=123,
                       collect_telemetry=telemetry)
    s.enable_block_sparse=True
    s.block_size=4
    s.mask.fill_(True);s.w_fast.zero_();s.u_syn.fill_(1.);s.stp_gain=1.
    return s


def witness(telemetry=False, kind='overflow'):
    x=torch.zeros(2,8);x[:,0]=3e38 if kind in ('overflow','global_closed') else 1.
    hint=torch.tensor([[0.]*4+[-1.]*4,[-1.]*4+[0.]*4])
    if kind=='global_closed': hint[1,:]=-1.
    results={}
    for mode in ('legacy','signed','plain'):
        s=owner(telemetry=telemetry)
        s.w_slow.zero_()
        if kind in ('overflow','global_closed'):
            s.w_slow[:4,0]=1e-38;s.w_slow[4:,0]=-2.
            x[1,0]=1.  # second sample's open row is finite; sample zero overflow is closed
        else:
            s.w_slow[:4,0]=1.;s.w_slow[4:,0]=-2.
        if mode=='legacy': out,gates=_column_drive(s,x,hint)
        else:
            with alternative(mode):out,gates=_column_drive(s,x,hint)
        post=gates[1]
        closed=out[~post];opening=out[post]
        results[mode]=dict(nonfinite_closed=int((~torch.isfinite(closed)).sum()),
                           nonfinite_open=int((~torch.isfinite(opening)).sum()),
                           negative_closed_zeros=int(((closed==0)&closed.signbit()).sum()),
                           closed_count=closed.numel(),output_bits=out.view(torch.int32).tolist(),
                           open_digest=raw_digest(opening),gate_digest=raw_digest(gates),
                           state_digest=raw_digest(s))
    return dict(telemetry=telemetry,kind=kind,results=results)


def parity(seed=123):
    # Independent actual physical Integrated schedule. Reset RNGs rather than
    # compare approximate tensors. Deliberately close a tile before a native tick.
    from test_scco_integration import reduced
    traces=[]
    for mode in ('legacy','signed'):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        c=reduced(seed=seed,zones=3,width=64)
        c.learning_enabled=True;c.life.training_active=False
        g=torch.Generator().manual_seed(seed+500)
        rows=[]
        from contextlib import nullcontext
        with alternative(mode) if mode=='signed' else nullcontext():
            for i in range(12):
                if i==4:c.life.training_active=True
                if i==8:c.chemistry.request_sleep()
                for col in c.moe_cortex.columns:
                    col.pyr.v_a[..., :16].fill_(col.pyr.cfg.e_l - 10.)
                out=c.life.tick(c,torch.rand(64,generator=g),route_lock_ids=[i%3,(i+1)%3])
                rows.append(dict(tick=c.chemistry.tick,state=data_sha256(c.export_runtime_state()),raw=raw_digest(out)))
        traces.append(rows)
    return dict(seed=seed,equal=traces[0]==traces[1],matches=sum(a==b for a,b in zip(*traces)),ticks=traces[0])


def benchmark():
    from contextlib import nullcontext
    results=[]
    for n,b in ((256,1),(256,8),(1024,1)):
        s=owner(n,n);g=torch.Generator().manual_seed(7)
        s.w_slow.copy_(torch.randn(n,n,generator=g)*.01)
        x=torch.randn(b,n,generator=g);x[:,n//8:]=0.
        hint=torch.zeros(b,n);hint[:,n//4:]=-1.
        samples={'legacy':[],'signed':[]}
        outputs={}
        for i in range(6):
            for mode in ('legacy','signed') if i%2==0 else ('signed','legacy'):
                with alternative(mode) if mode=='signed' else nullcontext():
                    for _ in range(3):out,_=_column_drive(s,x,hint)
                    start=time.perf_counter_ns()
                    for _ in range(30):out,gate=_column_drive(s,x,hint)
                    samples[mode].append((time.perf_counter_ns()-start)/30/1e6)
                    outputs[mode]=raw_digest((out,gate,s.borrow_drive_weight()))
        results.append(dict(n=n,batch=b,medians_ms={k:statistics.median(v) for k,v in samples.items()},
                            exact=outputs['legacy']==outputs['signed'],
                            ratio=statistics.median(samples['signed'])/statistics.median(samples['legacy'])))
    return results


def isolated_gate_benchmark():
    from torch.utils.benchmark import Timer
    results=[]
    for b,n in ((1,256),(8,256),(1,1024),(8,1024)):
        x=torch.randn(b,n);g=x>1
        rows={}
        for label,stmt in [('legacy','x*g.to(x.dtype)'),('signed','signed_gate(x,g)')]:
            a=Timer(stmt,globals=dict(x=x,g=g,signed_gate=signed_gate),num_threads=1).blocked_autorange(min_run_time=.15)
            rows[label]=dict(median_us=a.median*1e6,iqr_us=a.iqr*1e6,runs_per_measurement=a.number_per_run)
        results.append(dict(batch=b,width=n,**rows))
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parity',action='store_true');parser.add_argument('--benchmark',action='store_true')
    args=parser.parse_args()
    result=dict(torch=torch.__version__,device='cpu',threads=torch.get_num_threads(),
                witnesses=[witness(telemetry,kind) for telemetry in (False,True)
                           for kind in ('overflow','global_closed','finite')])
    if args.parity: result['parity']=[parity(seed) for seed in (11,314)]
    if args.benchmark:
        result['benchmark']=benchmark()
        result['isolated_gate_benchmark']=isolated_gate_benchmark()
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
