#!/usr/bin/env python3
"""Real-source physical feature geometry and matched full-vocabulary margin fits."""
from __future__ import annotations
import argparse,hashlib,json,random,shutil,sys,tempfile,time
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from tools.probes.native_language_source_v591 import facts,NEW,STABLE,sha_file
from tools.probes.deep_research.native_dht_version_window import VersionedExactDHT
from tools.probes.deep_research.native_knowledge_journal import NativeKnowledgeJournal
from tools.probes.deep_research.native_language_source_observation import observe_source_fact
from tools.probes.native_full_vocab_retention import digest,check_vocab,training_arrays,sphere_competitor_fit,raw_train_joint_margins
from tools.probes.native_source_margin_v596 import capture_sequence
from tools.probes.deep_research.native_balanced_margin import feature_geometry,balanced_margin_sphere_fit,exact_collision_ceiling
from tools.probes.deep_research.native_teacher_feature_archive import canonical_receipt_sha256,load_teacher_features


def inventory():
    old,new=facts()
    current=tuple(new)+tuple(f for f in old if int(f.key[0]) in STABLE)
    training=tuple((f"{f.key[0]}-{i}",replace(f,prompt=p)) for f in current
                    for i,p in enumerate((f.prompt,f"Element {f.key[0]}: state its chemical symbol.")))
    # These are independently predeclared NEW prompt forms; neither is used
    # to train or fit, and neither contains answer tokens.
    heldout=tuple(GenerationCase(f"{n}-held-{i}",f"held-{i}",
                  p,(v,)) for n,v in sorted({**NEW,**STABLE}.items())
                  for i,p in enumerate((f"Which symbol denotes the element whose atomic number is {n}?",
                                        f"Write the current chemical symbol of element number {n}.")))
    assert not {f.prompt for _,f in training}&{c.prompt for c in heldout}
    return old,new,training,heldout


def save_features(path,x,y,receipt,anchor_sha):
    np.savez_compressed(path,x=x.detach().cpu().numpy(),labels=np.asarray(y,dtype=np.int64))
    with np.load(path,allow_pickle=False) as data:
        xx=torch.from_numpy(data["x"].copy());yy=tuple(int(t) for t in data["labels"])
    assert torch.equal(xx,x) and yy==tuple(y)
    return dict(file=path.name,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                feature_matrix_sha256=data_sha256(xx),labels_sha256=data_sha256(yy),
                physical_receipt_sha256=data_sha256(receipt),canonical_receipt_json_sha256=canonical_receipt_sha256(receipt),source_anchor_W_sha256=anchor_sha,
                training_only=True,not_independent_native_checkpoint=True)


def run(seed,assets,out):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    t0=time.monotonic();state=dict(seed=seed,release_permitted=False,status="in_progress")
    def save():out.write_text(json.dumps(state,indent=2)+"\n")
    with tempfile.TemporaryDirectory(prefix="v597-source-margin-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for name in ("vocab.json","merges.txt"):shutil.copyfile(assets/name,target/name)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3
            ids=tuple(sorted(core._id_to_token_raw));core.spiking_language_loop.ensure_tokens(ids);assert len(ids)==50257
            old,new,train,held=inventory()
            train_ids={tuple(core.encode_text(f.prompt)) for _,f in train}
            held_ids={tuple(core.encode_text(c.prompt)) for c in held}
            assert len(train_ids)==len(train) and len(held_ids)==len(held) and not train_ids&held_ids
            state.update(preregistered_train=[dict(key=k,prompt=f.prompt,source_record_sha=f.digest()) for k,f in train],
                         preregistered_heldout=[dict(case_id=c.case_id,prompt=c.prompt,accepted=c.accepted) for c in held],
                         vocabulary_count=len(ids),vocabulary_sha256=data_sha256(ids));save()
            h=core.life.hippo.episodic;d=h.vsa_dht
            w=VersionedExactDHT(d,scope=data_sha256(("IUPAC V597",seed)),quiescent=True)
            j=NativeKnowledgeJournal(h,w,expected_revision=w.revision,quiescent=True)
            heads={};obs=[]
            for f in old+new:
                o=observe_source_fact(core,w,j,f,expected_head=j.head,expected_revision=w.revision,
                    previous=heads.get(f.key),modules=("hippocampus","spiking"),disposable=True)
                r=o["row"];heads[f.key]=r.version_sha256
                obs.append(dict(key=f.key,version=r.version_sha256,physical_ticks=o["physical_ticks"],
                                actual_updates=o["train_report"]["spiking_token_updates"]))
            w.close(d,expected_revision=w.revision)
            state.update(source_observations=obs,training_ticks=sum(o["physical_ticks"] for o in obs));save()
            loop=core.spiking_language_loop
            core.learning_enabled=False;core.life.learning_enabled=False;loop.learning_enabled=False
            core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
            check_vocab(core,ids)
            nonW=digest(core,omit_W=True);anchor=loop.w_projector.detach().clone();initial=digest(core)
            anchor_sha=data_sha256(anchor);receipts=[]
            with ExternalEvaluationBackupCache() as cache:
                for key,f in train:
                    xs,ys,r=capture_sequence(core,f,ids,cache)
                    r["key"]=key
                    receipts.append((xs,ys,r))
                    assert digest(core)==initial
            state.update(capture_receipts=[r[2] for r in receipts],same_owner_capture_rollback=True,
                         capture_ticks=sum(r[2]["physical_ticks"] for r in receipts));save()
            x,y=training_arrays(receipts);content=sum(t!=core.eos_token_id for t in y);eos=len(y)-content
            state.update(captured_content_events=content,captured_eos_events=eos)
            if not content or not eos:
                state["status"]="held_no_content_or_eos_event_support";save();return
            state["archive"]=save_features(out.with_name(f"seed-{seed}-features.npz"),x,y,[r[2] for r in receipts],anchor_sha)
            state["feature_geometry"]=feature_geometry(anchor,x,y,ids,core.eos_token_id)
            xx,yy=load_teacher_features(out.parent/state["archive"]["file"],state["archive"],[r[2] for r in receipts],expected_anchor_sha256=anchor_sha,expected_archive_sha256=state["archive"]["sha256"])
            assert torch.equal(xx,x) and yy==tuple(y)
            state["archive_exact_reuse_verified"]=True
            state["collision_ceiling"]=exact_collision_ceiling(xx,yy)
            state["source_anchor_W_sha256"]=anchor_sha;save()
            evals={};details={}
            for arm in ("stock","sphere_ce","sphere_joint_margin","balanced_full_margin"):
                if arm=="stock":candidate=anchor;detail={}
                elif arm=="balanced_full_margin":
                    candidate,active,detail=balanced_margin_sphere_fit(anchor,x,y,ids,eos=core.eos_token_id,
                          max_iter=48,margin=.1,tau=.1,ridge=.05)
                    detail["supported_token_ids"]=active
                else:
                    candidate,active,detail=sphere_competitor_fit(anchor,x,y,ids,ridge=.1,max_iter=48,
                         eos_id=core.eos_token_id,joint_margin=.1 if arm=="sphere_joint_margin" else None)
                    detail["supported_token_ids"]=active
                detail["training_raw_margins"]=raw_train_joint_margins(candidate,x,y,ids,core.eos_token_id)
                with torch.no_grad():core.spiking_language_loop.w_projector.copy_(candidate)
                assert data_sha256(core.spiking_language_loop.w_projector)==data_sha256(candidate)
                assert digest(core,omit_W=True)==nonW
                owner=digest(core)
                r=run_native_generation_probe(core,held,max_tokens=4,
                                  mesh_recovery_extra_windows=1,release_adaptation=True,max_physical_ticks=3500,max_seconds=180.)
                assert digest(core)==owner and digest(core,omit_W=True)==nonW
                evals[arm]=r;details[arm]=detail;state.update(arms=evals,fit=details);save()
                del candidate
            with torch.no_grad():core.spiking_language_loop.w_projector.copy_(anchor)
            assert digest(core)==initial
            state.update(status="complete",anchor_restored=True,nonW_unchanged=True,seconds=time.monotonic()-t0);save()
        finally:core.close()


def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[5971,5973])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json";run(seed,a.assets,path)
        r=json.loads(path.read_text())
        print(seed,r["status"],r.get("captured_content_events"),r.get("captured_eos_events"),
              [(k,v["completed_correct"],v["empty"],v["immediate_eos"]) for k,v in r.get("arms",{}).items()],flush=True)
if __name__=="__main__":main()
