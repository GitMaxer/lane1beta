"""Public native beam decoder, full vocabulary, bounded free generation.

A disposable reference intervention on the selected single native CA3 pole.
No target token, output restriction, teacher or text rewrite. No claimed
generation improvement merely because a different token appears.
"""
from contextlib import contextmanager
import json,random,re
from hashlib import sha256
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from .soma import physical_hook
from ..vsa2_stage6.physical import reference_memory
from ...global_merge.native_memory_response import code,interact
from ...blue_distributed_tangent.gram_sham import compile_sham

PROMPT="How should the charge be interpreted?"
TERMS=(('electric','electrical','battery','voltage','current'),('legal','crime','accused','accusation','offense'),('financial','fee','cost','price','payment'))
def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,torch.Tensor):return x.detach().cpu().tolist()
    raise TypeError(type(x))

@contextmanager
def pole_hook(core,expected,point):
    cls=type(core);original=cls.compute_clause_attractor_poles;seen=[]
    def wrapper(self,prompt,*args,**kwargs):
        p=original(self,prompt,*args,**kwargs)
        if self is not core or prompt!=expected:return p
        if len(p)!=1:raise RuntimeError('reference intervention requires one actual native pole')
        native=p[0]
        if native.ndim!=1 or native.numel()!=64:raise RuntimeError('exact 64D native pole required')
        y=native if point is None else torch.as_tensor(point,dtype=native.dtype,device=native.device)
        if not torch.isfinite(y).all():raise RuntimeError('invalid native reference')
        seen.append((native.detach().cpu().numpy().copy(),y.detach().cpu().numpy().copy()))
        return [y]
    try:
        cls.compute_clause_attractor_poles=wrapper
        yield seen
    finally:cls.compute_clause_attractor_poles=original

def run_generation(c,physical_restore,policies,_query,_panel,_sham,seed,fp):
    physical_restore()
    loop=c.spiking_language_loop;loop.learning_enabled=True
    try:loop.ensure_tokens(sorted(c._id_to_token_raw))
    finally:loop.learning_enabled=False
    assert len(loop.token_ids)==50257 and set(loop.token_ids)==set(range(50257))
    # This initialization is common to every arm, not task training.
    base=c.export_runtime_state()
    def digest():return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
    pin=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
    def reset():
        c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr)
        if digest()!=pin:raise RuntimeError('generation rollback failed')
    # Obtain actual single native pole once, restore all mutable state.
    pulses=c.compute_clause_attractor_poles(PROMPT)
    if len(pulses)!=1:
        physical_restore();return dict(status='reference_refused_multiclause',registered_vocab=50257)
    q=pulses[0].detach().cpu().numpy().astype(float)
    reset()
    rr0,_,_=reference_memory(seed);zs=np.stack([code(a) for a,b in rr0])
    rot,rank,dim=compile_sham(q.reshape(1,64),seed+76531)
    panel=np.stack([interact(q,v,.65) for v in zs]);sham=np.stack([interact(q,rot@v,.65) for v in zs])
    err=float(np.max(abs(panel.astype('<f4').astype(float)@panel.astype('<f4').astype(float).T-sham.astype('<f4').astype(float)@sham.astype('<f4').astype(float).T)))
    assert err<1e-6
    rows=[]
    # One held cue, three externally observed source states. No task learning.
    for arm,mode,xs in (('stock','native',[None]),('native_bound','native',panel),('contrast_bound','contrast',panel),('contrast_sham','contrast',sham)):
        for j,x in enumerate(xs):
            reset();t0=int(c.chemistry.tick)
            with pole_hook(c,PROMPT,x) as poles:
                with physical_hook(c,mode,policies) as rec:
                    r=c.pure_neural_generate_response(PROMPT,max_tokens=3,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0)
            assert len(poles)==1 and np.allclose(poles[0][0],q,rtol=0,atol=1e-7)
            assert set(c.spiking_language_loop.token_ids)==set(range(50257))
            ids=r['selected_surface_token_ids'];words=set(re.findall(r'[a-z]+',r['pure_weight_generated_response'].lower()))
            hit=bool(words.intersection(TERMS[j])) if arm!='stock' else None
            row=dict(seed=seed,track='generation',arm=arm,state=None if arm=='stock' else j,prompt=PROMPT,registered_vocab=len(c.spiking_language_loop.token_ids),
               route=r['generation_route'],finish=r['generation_finish_reason'],main_beam_entered=r['main_beam_entered'],ids=ids,decoder_ids=r['selected_decoder_decision_token_ids'],response=r['pure_weight_generated_response'],
               literal_target_hit=hit,physical_ticks=int(c.chemistry.tick)-t0,hook_calls=len(rec),input_sha=sha256(poles[0][1].astype('<f4').tobytes()).hexdigest(),
               evidence_trace=r.get('token_evidence_trace',[]),chemistry_tick=int(c.chemistry.tick),
               physiological_records=rec)
            fp.write(json.dumps(row,default=serial,allow_nan=False)+'\n');fp.flush()
            # Return aggregate outcome only; literal free texts retained in
            # private raw receipts. They are never used as new facts.
            rows.append({k:v for k,v in row.items() if k not in ('evidence_trace','physiological_records','ids','decoder_ids','response','prompt')})
            rows[-1].update(n_tokens=len(ids),output_sha=sha256(json.dumps(ids).encode()).hexdigest())
            print(seed,'generation',arm,j,row['finish'],len(ids),row['physical_ticks'],flush=True)
    reset();physical_restore()
    return dict(status='measured',registered_vocab=50257,trained=False,gram_error=err,rows=rows,
        source_reference_only=True,rollback_exact=True,output_restricted=False,physical_ticks=sum(r['physical_ticks'] for r in rows),
        literal_hits={a:sum(bool(r['literal_target_hit']) for r in rows if r['arm']==a) for a in ('native_bound','contrast_bound','contrast_sham')},
        distinct_sequences={a:len({r['output_sha'] for r in rows if r['arm']==a}) for a in ('native_bound','contrast_bound','contrast_sham')})
