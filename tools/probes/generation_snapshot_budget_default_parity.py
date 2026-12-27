"""Matched stock-default native CPU parity across two exact source checkouts.

Run with PYTHONPATH=.:tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 and save JSON.
Copy this exact script outside the repo when running the unmodified baseline.
Raw results exclude only latency_ms; the full raw post-generation state digest
is retained separately, and the *projected* state witness normalizes only the
known process-local object/pointer identities of apical memory_stamp. Tensor
content, shape, dtype, version, path inventory and RNG are not projected.
Each evaluation's actual same-owner full exact rollback is required.
"""
import json
from nightlab_native_fixtures import owner
from ziwago.organism.trainer_handoff import data_sha256


def witnesses(core):
    state=core.export_runtime_state()
    raw=data_sha256(state)
    cache=state['core'].get('_apical_episode_cache')
    if cache is not None and cache.get('memory_stamp') is not None:
        names=('w_ca3_attractors','w_ca3_sdr','w_ca3_salience',
               'w_episode_trace','w_episode_trace_len','sdr_column_usage')
        rows=cache['memory_stamp']['items']
        assert len(rows)==len(names)
        for name,row in zip(names,rows):
            v=row['items']
            assert len(v)==6 and v[0]==name and type(v[1]) is type(v[2]) is int
            # Process-local identities only, retaining shape/dtype/version.
            v[1]=0
            v[2]=0
    return raw,data_sha256(state)


rows=[]
for seed in (17,29,53):
    c=owner(seed)
    try:
        before=data_sha256(c.export_runtime_state())
        with c.evaluation_context(strict_content=True):
            out=c.pure_neural_generate_response('alpha gives beta query agent',max_tokens=2)
            out.pop('latency_ms',None)
            rows.append([seed,'eval',before,data_sha256(out),*witnesses(c)])
        assert data_sha256(c.export_runtime_state())==before
        out=c.pure_neural_generate_response('alpha gives beta query agent',max_tokens=2)
        out.pop('latency_ms',None)
        rows.append([seed,'live',before,data_sha256(out),*witnesses(c)])
    finally:
        c.close()
print(json.dumps(rows))
