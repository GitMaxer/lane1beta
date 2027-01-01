"""Exploratory cross-domain independent native decoder transfer, no new SLL fit."""
import json,random,re
import numpy as np
import torch
from ..vsa2_stage7.generation import pole_hook,TERMS
from ..vsa2_stage6.physical import reference_memory
from ..vsa2_stage8.physical import install,serial,counts
from ..vsa2_stage8.event_credit import scope
from ...global_merge.native_memory_response import code,interact
from ziwago.organism.trainer_handoff import data_sha256
PROMPT='Could you clarify this charge?'
def run(c,physical_reset,p0,local,rotated,seed,fp):
    physical_reset();loop=c.spiking_language_loop;loop.learning_enabled=True
    try:loop.ensure_tokens(sorted(c._id_to_token_raw))
    finally:loop.learning_enabled=False
    assert set(loop.token_ids)==set(range(50257))
    base=c.export_runtime_state();digest=lambda:data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
    basepin=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
    def reset(p=p0):
        c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert digest()==basepin
        install(c,p)
    records,_,_=reference_memory(seed);zs=np.stack([code(a) for a,b in records]);poles=c.compute_clause_attractor_poles(PROMPT);assert len(poles)==1
    q=poles[0].detach().cpu().numpy().astype(float);reset()
    rows=[]
    for arm,p in (('stock',p0),('branch_local',local),('branch_rotate',rotated)):
        for j,z in enumerate(zs):
            reset(p);x=interact(q,z,.5);t0=int(c.chemistry.tick)
            with pole_hook(c,PROMPT,x) as poles:
                with scope(c,'stock') as es:
                    r=c.pure_neural_generate_response(PROMPT,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=2)
            assert len(poles)==1 and np.allclose(poles[0][0],q,rtol=0,atol=1e-7)
            assert set(c.spiking_language_loop.token_ids)==set(range(50257));actual=int(c.chemistry.tick)-t0;assert actual==len(es)
            words=set(re.findall(r'[a-z]+',r['pure_weight_generated_response'].lower()))
            row=dict(seed=seed,track='generation',arm=arm,state=j,registered_vocab=50257,finish=r['generation_finish_reason'],actual_ticks=actual,n_tokens=len(r['selected_surface_token_ids']),literal_hit=bool(words.intersection(TERMS[j])),counts=counts(es),ids=r['selected_surface_token_ids'],response=r['pure_weight_generated_response'],events=es)
            fp.write(json.dumps(row,default=serial,allow_nan=False)+'\n');fp.flush();rows.append({k:v for k,v in row.items() if k not in ('ids','response','events','state')})
            print(seed,'generation',arm,j,row['finish'],row['literal_hit'],flush=True)
    reset();assert digest()==basepin;physical_reset()
    return dict(registered_vocab=50257,physical_ticks=sum(r['actual_ticks'] for r in rows),rollback_exact=True,source_reference_only=True,arms={arm:dict(exposures=sum(r['arm']==arm for r in rows),hits=sum(r['literal_hit'] for r in rows if r['arm']==arm),tokens=sum(r['n_tokens'] for r in rows if r['arm']==arm),ticks=sum(r['actual_ticks'] for r in rows if r['arm']==arm)) for arm in ('stock','branch_local','branch_rotate')})
