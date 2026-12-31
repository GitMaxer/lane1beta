"""Native full-vocabulary local SLL lesson and free held decoding.

Training targets are observed BPE tokens in fit sentences. Only the native
projector learned by the actual prediction+learn API is transferred to the
held decoder; other temporary SLL/AP effects are discarded. No target token
or identity is supplied during generation. The HKB field intervention is
still a declared reference, not autonomous memory grounding.
"""
import json,random,re
from hashlib import sha256
import numpy as np
import torch
from ..vsa2_stage7.generation import pole_hook,PROMPT,TERMS
from ..vsa2_stage6.physical import reference_memory
from ...global_merge.native_memory_response import code,interact
from ...blue_distributed_tangent.gram_sham import compile_sham
from ziwago.organism.trainer_handoff import data_sha256
from ..vsa2_stage8.event_credit import scope,Policy
from ..vsa2_stage8.physical import install,serial,counts,pin

# Source words explicitly observed in fit (not a generated answer), no held text.
LESSONS=(('Technicians charge the battery with a regulated voltage.',' battery'),
         ('Prosecutors can charge the suspect with fraud.',' suspect'),
         ('Hotels charge a booking fee to every guest.',' fee'))
PROMPT8='What does this charge mean?'

def run(c,physical_reset,p0,trained,seed,fp):
    policy=Policy()
    physical_reset();loop=c.spiking_language_loop;loop.learning_enabled=True
    try:loop.ensure_tokens(sorted(c._id_to_token_raw))
    finally:loop.learning_enabled=False
    assert set(loop.token_ids)==set(range(50257))
    base=c.export_runtime_state();digest=lambda:data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
    basepin=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate();w0=loop.w_projector.detach().clone()
    def reset(p=p0,projector=None):
        c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr)
        assert digest()==basepin
        install(c,p)
        if projector is not None:c.spiking_language_loop.w_projector=projector.clone()
    records,_,_=reference_memory(seed);zs=np.stack([code(a) for a,b in records]);lesson=[];w=w0
    for j,(sentence,target_piece) in enumerate(LESSONS):
        reset(p0,w);loop=c.spiking_language_loop
        ids=c.encode_text(sentence);parts=[c.decode_tokens([i]) for i in ids];assert ''.join(parts)==' '+sentence
        hits=[k for k,s in enumerate(parts) if s==target_piece]
        if len(hits)!=1 or hits[0]==0:raise ValueError('verified observed single BPE target required')
        k=hits[0];target=int(ids[k]);q=c.compute_stimulus_vec64(ids[:k]).detach().float().cpu().numpy();x=torch.as_tensor(interact(q,zs[j],.65),dtype=c.moe_cortex.w_router.dtype)
        loop.learning_enabled=True;loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;loop.projector_updates_enabled=True
        before=loop.w_projector.detach().clone();before_count=loop.total_updates
        def present(v):
            out=c._present_language_window(v,concepts=[],cortical_learning=False,hippocampal_learning=False,dwell_value_signal=.5,min_dwell=1,extra_windows=3)
            out.language_onset=True;return out
        try:
            with scope(c,'adaptive',policy,capture_credit=True) as es:
                logits,out=loop.step(x,loop.token_ids,learn=False,cortical_step=present)
                report=loop.learn(out,target,loop.token_ids,task_modulation=1.)
            w=loop.w_projector.detach().clone()
            change=float((w-before).norm());valid=bool(loop.last_spike_nonzero);updates=int(loop.total_updates-before_count)
            if not valid:assert change==0 and updates==0
            row=dict(seed=seed,track='native_token_lesson',state=j,observed_sentence=sentence,observed_token=target,observed_target=target_piece,
                source_index=k,report=report,actual_ticks=len(es),counts=counts(es),native_updated=updates,projector_delta=change,events=es,
                rank_before=int((logits>logits[loop.token_to_col[target]]).sum())+1)
            fp.write(json.dumps(row,default=serial,allow_nan=False)+'\n');fp.flush()
            lesson.append({k:v for k,v in row.items() if k not in ('events','observed_sentence','observed_token','observed_target','report')})
            print(seed,'lesson',j,valid,updates,change,flush=True)
        finally:loop.learning_enabled=False
    trained_projector_delta=float((w-w0).norm());reset(trained,w);assert torch.equal(c.spiking_language_loop.w_projector,w)
    poles=c.compute_clause_attractor_poles(PROMPT8);assert len(poles)==1
    q=poles[0].detach().cpu().numpy().astype(float);reset()
    R,_,_=compile_sham(q.reshape(1,64),seed+80831);panel=np.stack([interact(q,v,.65) for v in zs]);sham=np.stack([interact(q,R@v,.65) for v in zs]);gram=float(np.max(abs(panel.astype('f4').astype(float)@panel.astype('f4').astype(float).T-sham.astype('f4').astype(float)@sham.astype('f4').astype(float).T)));assert gram<1e-6
    rows=[]
    for arm,mode,p,wgt,xs in (('stock','stock',p0,None,panel),('dendrite_only','stock',trained,None,panel),('projector_only','stock',p0,w,panel),('combined','stock',trained,w,panel),('combined_sham','stock',trained,w,sham)):
        for j,x in enumerate(xs):
            reset(p,wgt);t0=int(c.chemistry.tick)
            with pole_hook(c,PROMPT8,x) as poles:
                with scope(c,mode,policy) as es:
                    r=c.pure_neural_generate_response(PROMPT8,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=2)
            assert len(poles)==1 and np.allclose(poles[0][0],q,rtol=0,atol=1e-7)
            assert set(c.spiking_language_loop.token_ids)==set(range(50257))
            ids=r['selected_surface_token_ids'];words=set(re.findall(r'[a-z]+',r['pure_weight_generated_response'].lower()));actual=int(c.chemistry.tick)-t0
            assert actual==len(es)
            row=dict(seed=seed,track='generation',arm=arm,state=j,registered_vocab=50257,finish=r['generation_finish_reason'],route=r['generation_route'],main_beam_entered=r['main_beam_entered'],n_tokens=len(ids),actual_ticks=actual,
                literal_hit=bool(words.intersection(TERMS[j])),counts=counts(es),ids=ids,response=r['pure_weight_generated_response'],events=es)
            fp.write(json.dumps(row,default=serial,allow_nan=False)+'\n');fp.flush()
            rows.append({**{k:v for k,v in row.items() if k not in ('ids','response','events')},'output_sha':sha256(json.dumps(ids).encode()).hexdigest()})
            print(seed,'generation',arm,j,row['finish'],row['n_tokens'],actual,flush=True)
    reset();assert digest()==basepin;physical_reset()
    return dict(lessons=lesson,projector_delta=trained_projector_delta,retained_projector=True,rows=rows,gram_error=gram,registered_vocab=50257,source_reference_only=True,rollback_exact=True,physical_ticks=sum(r['actual_ticks'] for r in rows)+sum(r['actual_ticks'] for r in lesson))
