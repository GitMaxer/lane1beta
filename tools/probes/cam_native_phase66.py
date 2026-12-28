"""Larger public native fixture: factorize SLL representation and Mesh credit plasticity.

This is validation of existing native flags, not a new local update theorem.
"""
import argparse,copy,json
from pathlib import Path
import torch
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES,inventory,evaluate
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def build_scaled(seed):
    from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
    from ziwago.organism.physiology import OrganismPhysiology
    from ziwago.cortex.son_reflection import SONReflectiveColumn
    c,old,*_=_build_forks(seed);cfg=copy.deepcopy(c.life.cfg)
    assert c.chemistry.tick==0
    c.chemistry=OrganismPhysiology(4,cfg=copy.deepcopy(c.chemistry.physiology_cfg),chemistry_cfg=copy.deepcopy(c.chemistry.cfg))
    c.son_column=SONReflectiveColumn(n_son_neurons=32,n_observed_columns=4,d_vec=64,seed=seed)
    c.moe_cortex=SparselyGatedCorticalMoE(4,256,64,top_k_active=2,seed=seed)
    c.spiking_language_loop=CoincidenceLanguageLoop(c.moe_cortex,seed=seed+1)
    c.spiking_language_loop.ensure_tokens(sorted(c._id_to_token_raw))
    c.enable_integrated_organism(cfg);c._neuromod_reference=c._raw_neuromod_gains()
    return c,old

def tensor_bank(c):
    loop=c.spiking_language_loop;m=c.moe_cortex.synaptic_mesh
    return dict(temporal=loop.temporal_encoder.clone(),mesh_encoder=loop.mesh_vector_encoder.clone(),router=c.moe_cortex.w_router.clone(),
       zonal=m.zone_connection_weights.clone(),recurrent=m.recurrent_connection_weights.clone(),projector=loop.w_projector.clone())

def run(seed):
    c,old=build_scaled(seed);wave,new_probe,fresh=inventory();source=runtime_source_sha256()
    origin=c.export_runtime_state();init=data_sha256(origin)
    def restore(state,digest):
        c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==digest
    try:
        make,indices=curriculum(c,old,1,"cam_scaled_common_old")
        pilot,plan=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(origin,init)
        old_train,_=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=.5,plan=plan);_same_exposure(pilot,old_train)
        state=c.export_runtime_state();old_anchor=data_sha256(state);baseline=evaluate(c,{"old":old},("native",),max_seconds=600.)
        make,indices=curriculum(c,wave[:4],1,"cam_scaled_new")
        pilot,plan=_wave(c,make,indices,2,old_anchor,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(state,old_anchor);ref=tensor_bank(c);arms={}
        for name,representation,mesh in (("native",True,True),("representation_off",False,True),("mesh_credit_off",True,False),("both_off",False,False)):
            loop=c.spiking_language_loop
            loop.representation_updates_enabled=representation;loop.mesh_synapse_updates_enabled=mesh
            anchor=_identity(c)
            t,_=_wave(c,make,indices,2,anchor,source,policy=POLICIES["native"],contrast=.5,plan=plan);_same_exposure(pilot,t)
            end=tensor_bank(c);changes={k:float((v-ref[k]).norm()) for k,v in end.items()}
            if not representation:assert changes["temporal"]==changes["mesh_encoder"]==0.
            result=evaluate(c,{"old":old,"new_train_probe":new_probe[:2],"fresh":fresh},("native",),max_seconds=600.)
            arms[name]=dict(training=t,representation_enabled=representation,mesh_credit_enabled=mesh,actual_weight_changes=changes,
                            start_hashes={k:data_sha256(v) for k,v in ref.items()},end_hashes={k:data_sha256(v) for k,v in end.items()},evaluation=result)
            print(seed,name,changes,[(k,v["conditional"]["correct_positions"],v["free"]["both_correct"]) for k,v in result["results"]["native"].items()],flush=True)
            restore(state,old_anchor)
        return dict(seed=seed,source_sha256=source,geometry=dict(columns=4,neurons_per_column=256,top_k=2),old_training=old_train,
                    old_baseline=baseline,new_pilot=pilot,arms=arms,initial_restored=True)
    finally:restore(origin,init)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[449,457,461]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded seeds and new output")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_SCALED_NATIVE_SLL_PLASTICITY_FACTORIAL",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
