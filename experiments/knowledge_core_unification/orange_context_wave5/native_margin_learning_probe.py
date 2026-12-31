#!/usr/bin/env python3
"""Orange-05 matched native local competition, scoped multidimensional core."""
from __future__ import annotations
import argparse,json,random,tempfile,shutil,time
from pathlib import Path
import numpy as np
import torch

from compiler import grounding,dataset,observed
from bpe_input import BPECodec,BPEInputAuthority
from bpe_benchmark import source_core,install_fact,fixture_request
from address import AddressAuthority
from native_flat_scope import NativeScope,require,pin
from native_flat_probe import summarize_panel
from native_transaction import execute,state_receipt
from transaction_causal_probe import render
from local_margin_credit import CreditPolicy
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.app.data import TokenizedDialogPair

# Fixed before any owner results. Old scene A/B and new scene C/D.
KNOWN=(("h1","h7","k0","giver"),("h1","h7","k0","receiver"),
       ("h4","h5","k1","giver"),("h4","h5","k1","receiver"))
SCHEDULE=((0,1)*4,(2,3)*3)
MODES=("stock","waterfill","guarded_waterfill")

def fixture(core,assets,seed):
    codec=BPECodec(assets);train,_=dataset();bind=BPEInputAuthority(codec,grounding(),train)
    k=source_core(seed);authority=AddressAuthority(k,input_binding=bind);train_items=[];tests=[]
    for i,(g,r,c,ask)in enumerate(KNOWN):
        install_fact(k,(g,r,c));lab=dict(roles=dict(giver=g,receiver=r),context=c,requested_role=ask)
        ob=observed("orange05-train-"+str(i),"source-panel",0,0,g,r,c,ask,aliases=(0,0,0,0,0))
        req=fixture_request(k,ob,lab);answer=next(s.literal.decode()for s in ob.slots if s.role==ask)
        pair=TokenizedDialogPair("research:orange05_actual",core.encode_text(ob.raw.decode()),core.encode_text(answer))
        require(authority.qualify(req).status=="observed","train source missing")
        train_items.append((req,pair,answer))
        tests.append((f"K{i}",i,req,answer))
        other=observed("orange05-held-"+str(i),"held-source-panel",1,1,g,r,c,ask,aliases=(1,1,1,1,1))
        held=fixture_request(k,other,lab)
        require(authority.qualify(held).status=="observed" and held.raw!=req.raw,"held source missing or duplicate")
        tests.append((f"H{i}",i,held,answer))
    # Correctly unobserved positive chart: no fact installed in UKC.
    ob=observed("orange05-absent","held",1,1,"h3","h2","k2","giver",aliases=(1,1,1,1,1))
    u=fixture_request(k,ob,dict(roles=dict(giver="h3",receiver="h2"),context="k2",requested_role="giver"))
    require(authority.qualify(u).status=="unknown","absent source fixture not unknown")
    tests.append(("U",None,u,None))
    return authority,train_items,tests

def run(seed,assets,out,modes=MODES):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=time.monotonic()
    report=dict(seed=seed,status="in_progress",release_permitted=False,arms={},schedule=SCHEDULE,modes=modes)
    def save():out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    save()
    with tempfile.TemporaryDirectory(prefix="orange05-native-")as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for n in ("vocab.json","merges.txt"):shutil.copyfile(assets/n,target/n)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3
            core.apical_feedback_enabled=True;core.use_ngrams=False
            loop=core.spiking_language_loop;ids=tuple(sorted(core._id_to_token_raw));loop.ensure_tokens(ids)
            require(len(ids)==50257,"full BPE vocabulary")
            # Hold representation gates identical in all arms to isolate
            # projector credit. Actual local column credit and physiology
            # continue natively; no artificial forward features or EOS mask.
            loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
            authority,items,tests=fixture(core,assets,seed)
            report["inventory"]=[dict(prompt=r.raw.decode(),answer=a,source_ids=p.stimulus_ids,response_ids=p.response_ids)for r,p,a in items]
            report["tests"]=[dict(case=g,role=i,prompt=r.raw.decode(),expected=a,source_status=authority.qualify(r).status)for g,i,r,a in tests]
            report["vocab_count"]=len(ids)
            anchor=core.export_runtime_state();root_sha=data_sha256(anchor);report["root_sha"]=root_sha;save()

            def evaluate(scope,which):
                training=core.export_runtime_state();training_sha=data_sha256(training)
                core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
                core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
                evaluation=core.export_runtime_state();evaluation_sha=data_sha256(evaluation);entries=scope.entries
                result={}
                for g,i,r,expected in tests:
                    if i is not None and i not in which:continue
                    core.load_runtime_state(evaluation,remove_missing_attributes=True,_transactional=False)
                    require(pin(core)==evaluation_sha and scope.entries==entries,"evaluation anchor drift")
                    before=core.chemistry.tick
                    with scope.scope(r)as panel:
                        gen=core.pure_neural_generate_response(r.raw.decode(),max_tokens=5,use_ngrams=False,
                                  beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True)
                    rec=summarize_panel(panel)
                    s=gen.get("pure_weight_generated_response","").strip();finish=gen.get("generation_finish_reason")
                    rec.update(output=s,finish_reason=finish,expected=expected,
                               correct=bool(expected is not None and s==expected and finish=="learned_eos"and all(m["eventful"]for m in panel.mesh)),
                               eventful=sum(m["eventful"]for m in panel.mesh),physical_ticks=core.chemistry.tick-before,
                               raw_native={key:value for key,value in gen.items()if isinstance(value,(str,int,float,bool,type(None)))})
                    result[g]=rec
                core.load_runtime_state(training,remove_missing_attributes=True,_transactional=False)
                require(pin(core)==training_sha and scope.entries==entries,"evaluation altered training owner")
                return result

            for mode in modes:
                core.load_runtime_state(anchor,remove_missing_attributes=True,_transactional=False)
                require(pin(core)==root_sha,"arm root mismatch")
                scope=NativeScope(core,authority,capacity=32);credit=CreditPolicy(mode,cap=64)
                arm=dict(steps=[],credits=[],phases={});report["arms"][mode]=arm;save()
                for phase,seq in enumerate(SCHEDULE):
                    for i in seq:
                        req,pair,_=items[i];n=len(credit.receipts);nh=len(credit.history)
                        result=execute(scope,req,pair,wave_idx=len(arm["steps"])+1,
                                       policy=lambda:credit.scope(core.spiking_language_loop,core.eos_token_id))
                        if result["status"]!="committed":
                            del credit.receipts[n:];del credit.history[nh:]
                            arm["steps"].append(dict(phase=phase,lesson=i,**render(result)));save()
                            raise RuntimeError(f"unqualified transaction {mode} lesson {i} {result['status']}")
                        arm["steps"].append(dict(phase=phase,lesson=i,**render(result)))
                        arm["credits"]=credit.receipts;save()
                    arm["phases"][str(phase)]=evaluate(scope,(0,1)if phase==0 else (0,1,2,3));save()
                    print(seed,mode,phase,{g:(r["output"],r["finish_reason"],r["correct"])for g,r in arm["phases"][str(phase)].items()},flush=True)
                arm["sidecar_rows"]=len(scope.entries);arm["final_owner_sha"]=pin(core);save()
            core.load_runtime_state(anchor,remove_missing_attributes=True,_transactional=False)
            require(pin(core)==root_sha,"final arm root restore")
            report.update(status="complete",root_restored=True,seconds=time.monotonic()-start);save()
        finally:core.close()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--modes",nargs="+",choices=MODES,default=MODES);a=p.parse_args()
    torch.set_num_threads(1);run(a.seed,a.assets,a.out,tuple(a.modes))
