"""Actual native V2 detached metadata and no-op vocabulary receipt A/B."""
import ast, json, statistics, subprocess, time
from pathlib import Path
import copy
import torch
from ziwago.organism import native_slot_bundle as nb
from ziwago.organism.trainer_handoff import data_sha256
from test_nightlab_14_native_bundle_ownership import owner
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop

BASE='dc442fcebc97d23aa29ef7a722ead54165440213'

def old_methods(names):
    src=subprocess.check_output(['git','show',BASE+':ziwago/organism/native_slot_bundle.py']).decode()
    nodes=[x for x in ast.parse(src).body if isinstance(x,ast.FunctionDef) and x.name in names]
    assert set(x.name for x in nodes)==set(names)
    ctx=dict(vars(nb))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<pinned-v2-native-handoff>','exec'),ctx)
    return [ctx[n] for n in names]

def run(seed):
    old_bundle,old_append=old_methods(('make_native_bundle','extend_native_vocabulary'))
    c=owner(seed);before=data_sha256(c.export_runtime_state())
    try:
        x=nb.export_native_bundle(c);p=copy.deepcopy(x['weights'])
        w=p['decoder_sll']['w_projector'];w[:,0].copy_(w[:,1])
        shared={'range':[-0.,1.], 'measurements':torch.tensor([-0.,.25])}
        corridors={s:shared for s in x['weights']}
        args=dict(learning_rule_id='fixture',live_refinement_mode='chemistry_gain_only',norm_corridors=corridors)
        a=old_bundle(x,p,**args);b=nb.make_native_bundle(x,p,**args)
        assert data_sha256(a)==data_sha256(b)
        results=[]
        for candidate in (a,b):
            with nb.stage_native_bundle(c,x,candidate,disposable=True) as staged:
                r=c.teacher_forced_likelihood('What sensory signals?','neurons',native_trace_diagnostics=True)
                results.append(dict(stage=staged,native_receipt_sha=data_sha256(r),physical_ticks=r['measured_physical_ticks']))
            assert data_sha256(c.export_runtime_state())==before
        assert results[0]==results[1]
        # Independent no-op repeated timing; whole state checks are outside
        # operation timer and included equally in both arm setup.
        ids=[t for t in c.spiking_language_loop.token_ids if t in c._id_to_token_raw][:3]
        timing=[[],[]];version_deltas=[[],[]];receipts=[[],[]]
        for i in range(8):
            for j in (0,1) if i%2==0 else (1,0):
                fn=(old_append,nb.extend_native_vocabulary)[j];t0=time.perf_counter();cpu0=time.process_time()
                v=c.spiking_language_loop.w_projector._version
                r=fn(c,ids,authorized=True)
                timing[j].append(dict(wall_ms=(time.perf_counter()-t0)*1000,process_cpu_ms=(time.process_time()-cpu0)*1000))
                version_deltas[j].append(c.spiking_language_loop.w_projector._version-v)
                assert data_sha256(c.export_runtime_state())==before
                receipts[j].append(data_sha256(r))
        assert receipts[0]==receipts[1]
        assert version_deltas[0]==[1]*8 and version_deltas[1]==[0]*8
        # Reconstruct a legal tiny recipient with a small vocabulary and
        # compare the genuine append path; no physical tick, full state exact.
        c.spiking_language_loop=CoincidenceLanguageLoop(c.moe_cortex,seed=seed+1)
        c.spiking_language_loop.ensure_tokens([0,1,31])
        initial=c.export_runtime_state();initial_sha=data_sha256(initial)
        appended=[]
        for fn in (old_append,nb.extend_native_vocabulary):
            c.load_runtime_state(initial,remove_missing_attributes=True)
            assert data_sha256(c.export_runtime_state())==initial_sha
            r=fn(c,[0,2,3],authorized=True)
            appended.append(dict(receipt=r,state_sha=data_sha256(c.export_runtime_state()),
                                 tokens=list(c.spiking_language_loop.token_ids)))
        assert appended[0]==appended[1]
        c.load_runtime_state(initial,remove_missing_attributes=True)
        assert data_sha256(c.export_runtime_state())==initial_sha
        return dict(seed=seed,original=before,bundle_sha=data_sha256(b),staged=results[0],
            no_op_version_deltas=version_deltas,no_op_receipt_sha=receipts[0][0],
            timings=timing,medians=[{k:statistics.median(r[k] for r in rows) for k in rows[0]} for rows in timing],
            true_append=appended[0],true_append_exact=True)
    finally:c.close()

if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(dict(base=BASE,rows=[run(19),run(73)]),sort_keys=True,allow_nan=False))
